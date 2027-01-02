"""Question in, answer out — the chat logic shared by the Kaggle notebook and the local launcher.

    from gramlab.system.chat import Chat
    chat = Chat(index=BM25Index.load(d), system=System.default(models_dir), generate=None)
    chat.ask("what is gravity")            -> Answer(text, kind, passage, why)

Order of business for a question:
  1. understand it (gramlab.system.questions): type + slots;
  2. exact local answer where one exists (arithmetic, conversion, date, counting, dictionary, word problem);
  3. retrieval: exact article title for definitions/identities, participants+action for event questions,
     several candidates, the first whose answer shape fits the type;
  4. the passage's records (through the board) are the evidence; the direction verifier flags a reversal
     between the question's (X, V, Y) and what the passage says;
  5. prose: a writer if one is given, else the verified record or the lead sentence.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..retrieval import clean_title
from .questions import understand, answer_local, pick_by_shape, Question


def _reg_title(d, t, i):
    """Title map keys: the lowercase title, and the same without a trailing period or comma ("Apple Inc." → "apple inc")."""
    k = t.lower()
    d.setdefault(k, i)
    k2 = k.rstrip(".,").strip()
    if k2 != k:
        d.setdefault(k2, i)


PATH_STOP = set("""the a an of in on at to for and or is are was were be been by with from as that this it its into than then
which who where when also most more very large small new old first following about often known many some such other
world major minor general special local national international official total number example examples
nation territory status variant native product population economy area region department service services
january february march april may june july august september october november december
institute academy research engineering department university company process series region people republic state
city town country area group member members term terms time year years form forms part parts type types""".split())


def bad_for(bad, title):
    return {b.lower() for a, b in bad if a.lower() == title.lower()}


@dataclass
class Answer:
    text: str
    kind: str                       # "exact" | "passage" | "none"
    qtype: str = ""
    title: str = ""
    why: str = ""
    evidence: list = field(default_factory=list)   # records from the passage that touch the question
    direction: str = ""             # "" | "supported" | "reversed" | "negated"
    path: dict = field(default_factory=dict)       # analysis path: {"spine": [...], "branches": [[a, b], ...]}
    actions: list = field(default_factory=list)    # ways to go deeper: chart / inspect / synthesize, with their args

    def __str__(self):
        tag = f"[{self.kind}: {self.qtype}" + (f" · read: {self.title} · {self.why}" if self.title else "") + "]"
        return f"{tag}\n{self.text}"


def PRIVATE(q):
    from .live import PERSONAL
    return bool(PERSONAL.search(q))


class Chat:
    DEFAULTS = {"learned": True, "exact": True, "title_first": True, "shape_check": True, "evidence": True, "writer": True,
                "candidates": 6, "max_words": 90, "components": None,      # components: None = all
                "mode": "passage", "articles": 16,                         # mode: passage | synthesize
                "senses": True, "enrich": True, "reader": True, "picker": True, "deep": True, "live": True, "spans": True}                            # ambiguous names: list the top senses; who/what answers carry key facts

    def __init__(self, index=None, system=None, generate=None, wordnet=None, max_words=90, candidates=6):
        self.index, self.system, self.generate, self.wn = index, system, generate, wordnet
        self.max_words, self.candidates = max_words, candidates
        self.opts = dict(self.DEFAULTS, max_words=max_words, candidates=candidates)
        self._title = {}
        if index is not None:
            for i, t in enumerate(index.titles):
                _reg_title(self._title, str(t), i)
        self.bm25 = getattr(index, "bm25", index)                 # title lookups go to the lexical index

    def remount_shard(self, name, path, weight, tier=None):
        """Reload one shard (bm25_user, bm25_chat) without restarting: MultiIndex.remount + title map refresh.
        Returns False when the index is not a MultiIndex (caller falls back to a full reload)."""
        from ..retrieval import BM25Index, MultiIndex
        import os
        if not isinstance(self.index, MultiIndex):
            return False
        if os.path.exists(os.path.join(str(path), "weights.npz")):
            self.index.remount(name, BM25Index.load(str(path)), weight, tier)
        else:
            self.index.unmount(name)
        self.refresh_titles()
        return True

    MOVABLE = ("user", "chat")      # shards that are remounted while the app runs (module shards too: "mod:*")

    def refresh_titles(self):
        """Refresh the title map after a shard swap without walking all 7.9M titles: the leading shards never move
        (general, domain shards), so only the tail — module, user and chat shards, ~20k titles — is re-registered.
        The first call turns the full map into the stable prefix by one scan; later calls cost the tail only."""
        ix = self.index
        stable = 0
        for (name, sh, _w) in ix.shards:
            if name.startswith("mod:") or name in self.MOVABLE:
                break
            stable += len(sh)
        if getattr(self, "_title_stable_n", None) != stable:
            # (re)derive the stable prefix: drop every entry that points into the movable tail
            d = self._title
            for k in [k for k, v in d.items() if v >= stable]:
                del d[k]
            self._title_stable_n = stable
            self._title_tail_keys = set()
        else:
            for k in self._title_tail_keys:
                self._title.pop(k, None)
            self._title_tail_keys = set()
        d = self._title
        n = len(ix.titles)
        before = set()
        for i in range(stable, n):
            t = str(ix.titles[i]).lower()
            for k in (t, t.rstrip(".,").strip()):
                if k not in d:
                    d[k] = i
                    self._title_tail_keys.add(k)
        self._year_in = {}

    # ------------------------------------------------------------------ retrieval
    def by_title(self, name):
        """The article titled exactly `name`; else, among articles whose title has exactly the name's content words
        ("Gravity", "Gravity (Gryffin album)" both key to {gravity}), the shortest title — the thing itself, not a
        namesake. Names are matched case-insensitively and without a trailing disambiguation."""
        from ..retrieval import cut_words, clean_title
        key = name.lower().strip()
        i = self._title.get(key)
        if i is None and hasattr(self.bm25, "title_matches"):
            cands = self.bm25.title_matches(name)
            if cands:
                # among namesakes ("Amazon (company)", "Amazon River", "Amazon (yacht)") the most mentioned one wins,
                # not the shortest; an exact clean title still comes first
                prom = getattr(self.bm25, "prominence", None)
                seen, firsts = set(), []
                for j in cands:
                    t = str(self.index.titles[j])
                    if t not in seen:
                        seen.add(t); firsts.append(j)
                scored = []
                for j in firsts[:60]:
                    t = str(self.index.titles[j])
                    scored.append((clean_title(t).lower() != key, -(prom(t) if prom else 0), len(t), j))
                i = min(scored)[3]
        if i is None:
            return None
        p = self.index.passage(i); p["text"] = cut_words(p["text"], self.max_words); p["score"] = 99.0; p["index"] = i
        return p

    def title_candidates(self, name, limit=40):
        """Passage indices of articles that answer to `name`: titled exactly so, else titled with `name` plus a
        disambiguator ("New York (state)"), else the longest word-prefix of `name` that is a title ("new york city" ->
        "New York"). Shorter, more prominent titles first."""
        from ..retrieval import analyze, clean_title
        bm = self.bm25
        words = name.lower().split()
        for n in range(len(words), len(words) - 1, -1):
            key = " ".join(words[:n])
            idx = []
            if key in self._title:
                idx.append(self._title[key])
            if hasattr(bm, "title_coverage"):
                terms = [t for t in analyze(key) if len(t) > 1]
                if terms:
                    cov = bm.title_coverage(terms)
                    pref = [i for i, c in cov.items() if c >= 0.5 and str(bm.titles[i]).lower().startswith(key)]
                    pref.sort(key=lambda i: (clean_title(str(bm.titles[i])).lower() != key, len(str(bm.titles[i])), i))
                    idx += pref[:limit]
            idx = list(dict.fromkeys(idx))
            if idx:
                return idx
        return []

    def attribute_passage(self, name, attr, per_title=40, need_number=True, alts=None):
        """Within the candidate articles for `name`, the first passage mentioning `attr` (or any of `alts`) with a
        number in it."""
        from ..retrieval import cut_words
        alts = [a for a in (alts or []) if a]
        from .questions import NUMBER, _has
        bm = self.bm25
        words = name.lower().split()
        heads = []
        for n in range(len(words), 0, -1):
            heads += self.title_candidates(" ".join(words[:n]))
        heads = list(dict.fromkeys(heads))
        if not heads:
            return None
        seen_titles = []
        titles = getattr(self.index, "titles", bm.titles)
        for h in heads:
            from ..retrieval import section_base as _sb
            t = str(titles[h]); tc = _sb(t).lower()
            same = lambda k: _sb(str(titles[k])).lower() == tc        # 'NVIDIA CORP — FY2019' … 'FY2025' are one run; '(film)' is another article
            # passages of one article are stored consecutively (per shard): rewind to the run's start, then walk forward
            start = h
            while start > 0 and same(start - 1):
                start -= 1
            if start in seen_titles or len(seen_titles) >= 12:
                continue
            seen_titles.append(start)
            j, n = start, 0
            best = None
            # does this run hold several records of the subject ('— FY2019' … '— FY2025')? then the latest statement wins
            k, multi = start, False
            while k < len(titles) and same(k) and k - start < 400:
                if str(titles[k]) != t:
                    multi = True; break
                k += 1
            while j < len(titles) and same(j) and n < max(per_title, 80):
                p = self.index.passage(j); n += 1
                words = re.findall(r"[a-z0-9]+", p["text"].lower())
                cue = _has(words, attr) or (attr == "used" and any(w in words for w in ("used", "treat", "treatment", "indicated", "prescribed"))) \
                    or any((" " + a + " ") in (" " + " ".join(words) + " ") or any(w.startswith(a) for w in words) for a in alts)
                if cue and (NUMBER.search(p["text"]) or not need_number):
                    p["text"] = cut_words(p["text"], self.max_words); p["score"] = 90.0; p["index"] = j
                    if not need_number and not multi:
                        return p                                  # one article: the first sentence that states it
                    # several dated records of the subject (one per fiscal year): the latest statement wins
                    yrs = [int(y) for y in re.findall(r"\b((?:19|20)\d\d)\b", p["text"])]
                    key = max(yrs) if yrs else 0
                    if best is None or key > best[0]:
                        best = (key, p)
                j += 1
            if best is not None:
                return best[1]
        return None

    def _prefer_title(self, u, cands):
        """Stable re-order of retrieval candidates: an article titled like the question's subject or patient first."""
        names = {x.lower().strip() for x in (u.subject, u.patient) if x}
        from ..retrieval import clean_title
        def rank(p):
            t = clean_title(str(p.get("title", ""))).lower()
            return 0 if t in names else 1
        return sorted(cands, key=rank)

    def retrieve(self, q, k):
        return self.index.retrieve(q, k=k, max_words=self.max_words) if self.index is not None else []

    def by_name(self, name, limit=80, scan=3000):
        """Articles whose title contains every word of `name` ("Churchill" -> Winston Churchill, Churchill (band),
        Churchill Downs ...), the most prominent first. Prominence = passages mentioning the full title; computed for up
        to `scan` titles (exact-key and short titles first, then BM25's favourites), no passage reads until the top
        `limit`. The identity route then keeps the biographical ones."""
        from ..retrieval import cut_words, analyze, clean_title
        bm = self.bm25
        if not hasattr(bm, "title_coverage"):
            return []
        terms = [t for t in analyze(name) if len(t) > 1]
        if not terms:
            return []
        cov = bm.title_coverage(terms)
        floor = 0.3 if len(terms) == 1 else 0.5                   # "Kennedy" must reach "John F. Kennedy" (1/3)
        pool = [i for i, c in sorted(cov.items(), key=lambda x: (-x[1], len(str(bm.titles[x[0]]).split()), x[0])) if c >= floor]
        if len(pool) > scan:                                      # keep BM25's favourites in the scanned set
            fav = [i for _, i in bm.search(name, k=500) if i in cov and cov[i] >= floor]
            pool = list(dict.fromkeys(fav + pool))[:scan]
        prom = getattr(bm, "prominence", lambda t: 0)
        pool = list(dict.fromkeys(self._title.get(str(bm.titles[i]).lower(), i) for i in pool))   # the article's lead passage, once
        ranked = sorted(pool, key=lambda i: -prom(bm.titles[i]))[:limit]
        out = []
        for i in ranked:
            p = self.index.passage(i); p["text"] = cut_words(p["text"], self.max_words); p["score"] = 50.0; p["index"] = i
            out.append(p)
        return out

    def parse(self, q):
        """Rules, then the question bank (bank.py). Keeps the confidence and the way it was read for the UI/teacher."""
        from .bank import understand_with_bank, canon_attr
        u, conf, how = understand_with_bank(q, getattr(self, "data_dir", None))
        attr = (u.extra or {}).get("attribute")
        if attr and canon_attr(attr) != attr and canon_attr(attr) in ("adverse", "chief executive", "net income", "revenue", "border", "founded"):
            attr = canon_attr(attr); u.extra["attribute"] = attr
        if u.type == "instances" and attr:
            u.type = "aspect"                                  # "foods rich in X": the passage in X's article about food
        if u.type == "identity" and attr in ("ceo", "head", "chief executive"):
            u.type = "aspect"; u.extra["attribute"] = attr = "chief executive"
        self.last_parse = {"type": u.type, "subject": u.subject, "attribute": attr, "confidence": conf, "how": how}
        return u

    def route(self, q):
        u = self.parse(q)
        o = self.opts
        self.max_words, self.candidates = o["max_words"], o["candidates"]
        # learned relevance (gramlab.system.learn): a question or subject the user has already corrected
        mem = getattr(self, "memory", None)
        if mem is not None and o.get("learned", True):
            got = mem.lookup(q, u.subject or "")
            if got:
                hit = self.by_title(got[0])
                if hit:
                    return u, hit, got[1]
        # "mayor of new york", "president of france": the office article first ("Mayor of New York City"), whose lead
        # names the holder; the attribute passage inside the place article is the fallback
        attr = (u.extra or {}).get("attribute")
        if attr in ("mayor", "president", "governor") and u.subject:
            for t in (f"{attr} of {u.subject}", f"{attr} of {u.subject} city", f"{attr} of the {u.subject}", f"{attr}s of {u.subject}"):
                if self._title.get(t) is not None:
                    hit = self.by_title(t)
                    if hit:
                        u.subject = t
                        return u, hit, f"office article '{hit['title']}' — its lead names the current holder (as of the index date)"
        if o["title_first"] and u.type in ("identity", "definition") and u.subject:
            return self.route_subject(u)
        return self._route_rest(u, q)

    def by_acronym(self, acr, all_hits=False):
        """LLM → Large language model: the article whose lead introduces the acronym in brackets, most mentioned first.
        A WordNet expansion whose article exists (RAM → Random-access memory) comes first."""
        from ..retrieval import cut_words
        a = acr.upper().strip()
        if not (2 <= len(a) <= 6 and a.isalpha()):
            return None
        wn_hits = []
        for exp in self.wordnet_expansions(acr):
            if self._title.get(exp.lower()) is not None:
                p = self.by_title(exp)
                if p is not None:
                    p["text"] = cut_words(p["text"], self.max_words); p["score"] = 98.0
                    wn_hits.append(p)
        if wn_hits and not all_hits:
            return wn_hits[0]
        pat = re.compile(r"\(\s*(?:the\s+)?" + re.escape(a) + r"s?\s*[;,)]")
        prom = getattr(self.bm25, "prominence", lambda t: 0)
        hits = []
        for sc, j in self.bm25.search(a, k=1200 if all_hits else 80):
            p = self.index.passage(j)
            t = str(p["title"])
            words = re.findall(r"[A-Za-z][\w']*", t)              # hyphens split: Neuro-linguistic programming → N L P
            if any(w.upper() == a for w in words):            # "LLM Lettering": a namesake, not the expansion
                continue
            initials = "".join(w[0] for w in words if w.lower() not in ("of", "the", "and", "for", "in", "on", "a", "an", "de", "la")).upper()
            if pat.search(p["text"][:400]):
                hits.append((initials != a, -(prom(t) if prom else 0), -sc, j, p))
        if not hits and not wn_hits:
            return [] if all_hits else None
        hits.sort(key=lambda x: x[:4])
        if all_hits:
            out, seen = [], set()
            for p in wn_hits:
                if p["title"] not in seen:
                    seen.add(p["title"]); out.append(p)
            for h in hits:
                if h[0] or h[4]["title"] in seen:              # expansions only: titles whose initials spell the acronym
                    continue
                seen.add(h[4]["title"]); h[4]["index"] = h[3]; out.append(h[4])
            return out
        if not hits:
            return wn_hits[0]
        p = hits[0][4]; p["text"] = cut_words(p["text"], self.max_words); p["score"] = 98.0; p["index"] = hits[0][3]
        return p

    def by_context(self, name, context, debug=None):
        """'nlp in psychology', 'mercury in astronomy': among the articles that answer to the name (exact title,
        namesakes, acronym expansions), the one whose text is most about the context words. Returns (passage, why)."""
        from ..retrieval import cut_words, analyze, clean_title
        ctx = [t for t in analyze(context) if len(t) > 2]
        if not ctx:
            return None, ""
        # "inheritance tax in new york": a place after "in" is where, not which sense — leave it to the normal route
        pi = self._title.get(context.lower().strip())
        if pi is not None:
            lead = str(self.index.passage(pi).get("text", ""))[:300].lower()
            if re.search(r"\b(?:city|state|country|borough|county|region|town|village|island|province|capital|nation|municipality)\b", lead):
                return None, "place"
        cands = []
        seen = set()
        for p in (self.by_acronym(name, all_hits=True) or []) + self.by_name(name, limit=25):
            t = str(p.get("title", ""))
            if t in seen:
                continue
            seen.add(t); cands.append(p)
        if not cands:
            return None, ""
        # the main index holds one lead passage per article, so matching is on the lead: a context word counts when
        # a word of the lead shares its stem (psychology ~ psychotherapy ~ psychological: first 6 letters)
        stems = [c[:6] if len(c) >= 6 else c + "\x00" for c in ctx]      # short words (new, law) must match whole
        scored = []
        for p in cands:
            t = str(p["title"])
            body = " ".join(x.get("text", "") for x in (self.article_passages(t, limit=20) or [p])).lower()
            words = re.findall(r"[a-z][a-z-]+", body)
            n = max(1, len(words))
            match = lambda w: any((w.startswith(st) if not st.endswith("\x00") else w == st[:-1]) for st in stems)
            hits = sum(1 for w in words if match(w))
            title_hit = any(match(w) for w in re.findall(r"[a-z][a-z-]+", clean_title(t).lower()))
            dens = hits / n * 1000
            scored.append((dens + (5 if title_hit else 0), hits, p, t))
            if debug is not None:
                debug.append({"title": t, "hits": hits, "words": n, "head": body[:120]})
        scored.sort(key=lambda x: -x[0])
        best = scored[0]
        if best[1] == 0:
            return None, ""
        p = dict(best[2]); p["text"] = cut_words(p["text"], self.max_words); p["score"] = 97.0
        runner = f"; next: {scored[1][3]} ({scored[1][1]} hits)" if len(scored) > 1 else ""
        return p, f"sense by context — '{best[3]}' has {best[1]} word(s) of the {'/'.join(ctx)} family in its lead{runner}"


    def _plain_over_namesake(self, u, namesake_title: str):
        """'nuclear energy' → the only same-named article is a sculpture; the article people mean is the plain-titled
        one that introduces the name as an alias in its lead, or that shares the name's words and outranks the
        namesake for the name. Returns (passage, why) or (None, '')."""
        nm = u.subject.lower().strip()
        prom = getattr(self.bm25, "prominence", lambda t: 0)
        from ..retrieval import cut_words, clean_title
        alias = re.compile(r"^[^.]{0,160}?\b(?:or|also (?:called|known as|termed)|commonly (?:called|known as)|sometimes (?:called|known as)|referred to as)\s+(?:an? |the )?" + re.escape(nm) + r"\b", re.I)
        results = list(self.bm25.search(nm, k=40))
        for sc, j in results:
            p = self.index.passage(j); t = str(p.get("title", ""))
            if not re.search(r"\(.+\)\s*$", t) and alias.match(p.get("text", "")[:300]):
                p["text"] = cut_words(p["text"], self.max_words); p["score"] = 97.0; p["index"] = j
                return p, f"alias — '{t}' introduces '{u.subject}' in its lead; the same-named '{namesake_title}' is a namesake"
        # the name is a common noun phrase (WordNet knows it): its synonym lemmas, or a near-synonym head word swap
        # (nuclear energy ↔ nuclear power), as exact plain titles
        wn = getattr(self, "wn", None)
        tries = []
        if wn is not None:
            try:
                for off in wn.synsets(nm.replace(" ", "_"), "n"):
                    for lem in wn.lemmas("n", off):
                        tries.append(lem.replace("_", " ").lower())
            except Exception:
                pass
        SWAP = {"energy": "power", "power": "energy", "disease": "disorder", "disorder": "disease", "car": "automobile", "automobile": "car", "film": "movie", "movie": "film", "drug": "medication", "medication": "drug"}
        words = nm.split()
        for i, w in enumerate(words):
            if w in SWAP:
                tries.append(" ".join(words[:i] + [SWAP[w]] + words[i + 1:]))
        found = []
        for t_try in dict.fromkeys(tries):
            if t_try == nm:
                continue
            j = self._title.get(t_try)
            if j is not None and not re.search(r"\(.+\)\s*$", str(self.index.titles[j])):
                found.append((prom(str(self.index.titles[j])), j))
        if found:
            found.sort(reverse=True)                       # Nuclear power (thousands of mentions) over Atomic energy (a stub)
            pr, j = found[0]
            p = self.index.passage(j)
            p["text"] = cut_words(p["text"], self.max_words); p["score"] = 96.0; p["index"] = j
            return p, f"'{self.index.titles[j]}' — the concept '{u.subject}' under its other name ({pr:,} mentions); the same-named '{namesake_title}' is a namesake"
        nmw = {w for w in re.findall(r"[a-z]{4,}", nm)}
        cand, ex_rank = None, None
        for rank, (sc, j) in enumerate(results):
            t = str(self.index.titles[j]) if j < len(self.index.titles) else ""
            if t == namesake_title:
                ex_rank = rank
                if cand is None:
                    break
            if cand is None and t and not re.search(r"\(.+\)\s*$", t) and (nmw & set(re.findall(r"[a-z]{4,}", clean_title(t).lower()))) and rank < 10:
                cand = (rank, j, t)
        if cand and (ex_rank is None or cand[0] < ex_rank):
            rank, j, t = cand
            p = self.index.passage(j)
            p["text"] = cut_words(p["text"], self.max_words); p["score"] = 96.0; p["index"] = j
            return p, f"'{t}' (rank {rank + 1} for '{u.subject}') over the same-named '{namesake_title}', which ranks {'lower' if ex_rank is not None else 'outside the top 40'}"
        return None, ""

    def route_subject(self, u):
        """who/what is X, tell me about X: exact title → prominent biography → namesake, with honest labels."""
        o = self.opts
        if True:
            # Order of preference for "who/what is X" / "tell me about X":
            #   1. the article titled exactly X (Gravity, Marie Curie);
            #   2. no exact title: a biography among the articles whose title contains X ("Churchill" -> Winston
            #      Churchill, "einstein" -> Albert Einstein) — a bare surname or first name usually means the person;
            #   3. the shortest namesake ("Gravity (software)") — a last resort, flagged as such.
            from .questions import looks_biographical, bio_score
            from ..retrieval import clean_title
            exact_i = self._title.get(u.subject.lower().strip())
            ctx = (u.extra or {}).get("context")
            if ctx:
                hit, why = self.by_context(u.subject, ctx)
                if hit is not None:
                    return u, hit, why
                if why == "place":
                    # "<topic> in <place>": a passage about the topic that names the place, else the topic's article
                    sw = [w for w in re.findall(r"[a-z0-9-]+", u.subject.lower()) if len(w) > 2]
                    pw = [w for w in re.findall(r"[a-z]+", ctx.lower()) if len(w) > 2]
                    for c in self.retrieve(f"{u.subject} {ctx}", max(self.candidates, 12)):
                        tl = (str(c.get("title", "")) + " " + c.get("text", "")).lower()
                        if all(w in tl for w in sw) and all(w in tl for w in pw):
                            return u, c, f"'{u.subject}' in {ctx} — passage naming both"
                    u.extra = dict(u.extra or {}); u.extra.pop("context", None)
                    exact_i = self._title.get(u.subject.lower().strip())
            # an initial and a surname ("z mamdani", "jf kennedy"): biographies titled with the surname whose first
            # name(s) start with those letters, most prominent first
            mi = re.match(r"^([a-z]{1,2})\.?\s+([a-z][a-z'-]{2,})$", u.subject.lower().strip())
            if exact_i is None and mi:
                import math
                prom = getattr(self.bm25, "prominence", lambda t: 0)
                pool = [p for p in self.by_name(mi.group(2)) if bio_score(p["text"]) >= 2]
                ini = mi.group(1)
                def fits(t):
                    parts = clean_title(str(t)).lower().split()
                    return len(parts) >= 2 and parts[-1] == mi.group(2) and "".join(w[0] for w in parts[:-1]).startswith(ini)
                pool = [p for p in pool if fits(p["title"])]
                if pool:
                    pool.sort(key=lambda p: (-math.log1p(prom(p["title"])), len(str(p["title"]))))
                    return u, pool[0], f"initial + surname → '{pool[0]['title']}' ({prom(pool[0]['title']):,} mentions)"
            # an initial and a surname ("z mamdani", "jf kennedy"): biographies titled with the surname whose first
            # name(s) start with those letters, most prominent first
            mi = re.match(r"^([a-z]{1,2})\.?\s+([a-z][a-z'-]{2,})$", u.subject.lower().strip())
            if exact_i is None and mi:
                import math
                prom = getattr(self.bm25, "prominence", lambda t: 0)
                pool = [p for p in self.by_name(mi.group(2)) if bio_score(p["text"]) >= 2]
                ini = mi.group(1)
                def fits(t):
                    parts = clean_title(str(t)).lower().split()
                    return len(parts) >= 2 and parts[-1] == mi.group(2) and "".join(w[0] for w in parts[:-1]).startswith(ini)
                pool = [p for p in pool if fits(p["title"])]
                if pool:
                    pool.sort(key=lambda p: (-math.log1p(prom(p["title"])), len(str(p["title"]))))
                    return u, pool[0], f"initial + surname → '{pool[0]['title']}' ({prom(pool[0]['title']):,} mentions)"
            # "nuclear energy" → the only exact title is a sculpture: when the exact match is a parenthesised title and
            # another, more prominent article introduces the name as an alias in its lead ("Nuclear power, or nuclear
            # energy, is …"), that article is the subject
            if exact_i is not None and re.search(r"\(.+\)\s*$", str(self.index.titles[exact_i])):
                nm = u.subject.lower().strip()
                prom = getattr(self.bm25, "prominence", lambda t: 0)
                alias = re.compile(r"^[^.]{0,160}?\b(?:or|also (?:called|known as|termed)|commonly (?:called|known as)|sometimes (?:called|known as)|referred to as)\s+(?:an? |the )?" + re.escape(nm) + r"\b", re.I)
                best = None
                for sc, j in self.bm25.search(nm, k=120):
                    p = self.index.passage(j)
                    t = str(p.get("title", ""))
                    if re.search(r"\(.+\)\s*$", t):
                        continue
                    if alias.match(p.get("text", "")[:300]):
                        pr = prom(t)
                        if best is None or pr > best[0]:
                            best = (pr, p, j, t)
                if best and best[0] > prom(str(self.index.titles[exact_i])):
                    pr, p, j, t = best
                    from ..retrieval import cut_words
                    p["text"] = cut_words(p["text"], self.max_words); p["score"] = 97.0; p["index"] = j
                    return u, p, f"alias — '{t}' introduces '{u.subject}' in its lead ({pr:,} mentions; the exact title '{self.index.titles[exact_i]}' is a namesake)"
                # no alias sentence: among the best-matching passages for the name, the first plain-titled article that
                # shares a content word with it, if it ranks above the namesake's own passage ("nuclear energy": Nuclear
                # power ranks far above the sculpture)
                nmw = {w for w in re.findall(r"[a-z]{4,}", nm)}
                cand, ex_rank = None, None
                for rank, (sc, j) in enumerate(self.bm25.search(nm, k=40)):
                    t = str(self.index.titles[j]) if j < len(self.index.titles) else ""
                    if j == exact_i or t == str(self.index.titles[exact_i]):
                        ex_rank = rank
                        if cand is None:
                            break
                    if cand is None and t and not re.search(r"\(.+\)\s*$", t) and (nmw & set(re.findall(r"[a-z]{4,}", clean_title(t).lower()))) and rank < 10:
                        cand = (rank, j, t)
                if cand and (ex_rank is None or cand[0] < ex_rank):
                    rank, j, t = cand
                    p = self.index.passage(j)
                    from ..retrieval import cut_words
                    p["text"] = cut_words(p["text"], self.max_words); p["score"] = 96.0; p["index"] = j
                    return u, p, f"'{t}' (rank {rank + 1} for '{u.subject}') over the exact title '{self.index.titles[exact_i]}', a namesake that ranks {'lower' if ex_rank is not None else 'outside the top 40'}"
            if exact_i is not None:
                hit = self.by_title(u.subject)
                if u.type == "definition" or looks_biographical(hit["text"]):
                    return u, hit, "title"
            if exact_i is None and len(u.subject.split()) >= 2:
                got = self.topic_article(u.subject)
                if got:
                    return u, got[0], got[1]
            # a definition of a common word ("what is gravity") never means a person; a definition of something WordNet
            # does not know ("tell about einstein") may
            syn = self.wn.synsets(u.subject.lower().strip().replace(" ", "_"), "n") if (u.type == "definition" and self.wn is not None) else []
            lex = (lambda off: self.wn.lexname("n", off)) if hasattr(self.wn, "lexname") else (lambda off: "")
            common = bool(syn) and not any(lex(off) == "noun.person" for off in syn)   # "einstein" is a person noun
            bios = [] if common else [p for p in self.by_name(u.subject) if bio_score(p["text"]) >= 2]
            if bios:
                # strongest biography first; among equals, the most prominent namesake (how many passages mention the
                # full name: Albert Einstein ≫ Dan Einstein), then the shortest title
                import math
                prom = getattr(self.bm25, "prominence", lambda t: 0)
                bios.sort(key=lambda p: (-bio_score(p["text"]), -math.log1p(prom(p["title"])), len(str(p["title"]))))
                if exact_i is not None:
                    # "tell me about Hong Kong": the article titled exactly so (a city) beats a person who merely shares
                    # the words (He Hong) unless the person is far more talked about
                    hit = self.by_title(u.subject)
                    if hit and prom(hit["title"]) * 3 >= prom(bios[0]["title"]):
                        return u, hit, "title"
                others = "; ".join(f"{b['title']} (bio {bio_score(b['text'])}, {prom(b['title']):,})" for b in bios[1:4])
                return u, bios[0], f"most prominent biography titled with the name ({prom(bios[0]['title']):,} mentions; bio score {bio_score(bios[0]['text'])})" + (f" — next: {others}" if others else "")
            if exact_i is None and 2 <= len(u.subject.strip()) <= 6 and u.subject.strip().isalpha():
                hit = self.by_acronym(u.subject)
                if hit:
                    wx = [e for e in self.wordnet_expansions(u.subject) if e.lower() == str(hit["title"]).lower()]
                    return u, hit, (f"acronym — WordNet gives {u.subject.upper()} = {wx[0]}" if wx else f"acronym — '{hit['title']}' introduces ({u.subject.upper()}) in its lead")
            if exact_i is None and hasattr(self.bm25, "correct") and not getattr(u, "_corrected", False):
                words = u.subject.lower().split()
                fixed = [self.bm25.correct(w) if len(w) >= 4 else w for w in words]
                if fixed != words and (self._title.get(" ".join(fixed)) is not None or self.by_name(" ".join(fixed), limit=1)):
                    u2 = Question(u.type, u.text, subject=" ".join(fixed)); u2.extra = dict(u.extra or {}); u2._corrected = True
                    uu, hit, why = self.route_subject(u2)
                    return uu, hit, f"spelling: '{u.subject}' → '{' '.join(fixed)}'; " + why
            hit = self.by_title(u.subject)
            if hit:
                t = clean_title(str(hit["title"])).lower()
                if re.search(r"\(.+\)\s*$", str(hit["title"])) and t == u.subject.lower().strip():
                    p2, why2 = self._plain_over_namesake(u, str(hit["title"]))
                    if p2 is not None:
                        return u, p2, why2
                why = "title" if exact_i is not None else (f"namesake — no article titled '{u.subject}' in this index" if t != u.subject.lower().strip() else "title (disambiguated, most mentioned)")
                return u, hit, why
        return self._route_rest(u, u.text)

    TOPIC_SYN = {"finances": "economy", "finance": "economy", "financial": "economy", "financials": "economy", "money": "economy", "business": "economy",
                 "people": "demographics", "population": "demographics", "weather": "climate", "past": "history", "map": "geography", "land": "geography",
                 "politics": "politics", "government": "government", "culture": "culture", "food": "cuisine", "cooking": "cuisine", "transport": "transport",
                 "transportation": "transport", "education": "education", "health": "health", "healthcare": "health", "military": "military", "army": "military",
                 "sports": "sport", "tourism": "tourism", "religion": "religion", "languages": "languages", "language": "languages", "economics": "economy",
                 "markets": "economy", "real estate": "housing", "property": "housing", "housing": "housing", "energy": "energy", "agriculture": "agriculture"}

    def topic_article(self, phrase: str):
        """'hong kong finances' / 'finances of hong kong' / 'new york economy' → the article 'Economy of Hong Kong',
        'Economy of New York (state)' …: split the phrase into a known subject and a topic, try '<Topic> of <X>',
        '<Topic> in <X>', '<X> <topic>' with topic synonyms; returns (passage, why) or None."""
        pl = phrase.lower().strip(" ?.")
        m = re.match(r"^(.+?)\s+(?:of|in)\s+(.+)$", pl)
        splits = []
        if m:
            splits.append((m.group(2), m.group(1)))               # "finances of hong kong"
        words = pl.split()
        for k in range(len(words) - 1, 0, -1):                    # "hong kong finances": longest known prefix as the subject
            x, topic = " ".join(words[:k]), " ".join(words[k:])
            if self._title.get(x) is not None:
                splits.append((x, topic)); break
        for x, topic in splits:
            topic = topic.strip()
            tops = [topic, self.TOPIC_SYN.get(topic, topic), topic.rstrip("s")]
            for tp in dict.fromkeys(tops):
                for cand in (f"{tp} of {x}", f"{tp} of the {x}", f"{tp} in {x}", f"{x} {tp}", f"{tp} of {x} (state)", f"{tp} of {x} city"):
                    i = self._title.get(cand)
                    if i is not None:
                        hit = self.by_title(str(self.index.titles[i]))
                        if hit:
                            return hit, f"topic article '{hit['title']}' for '{phrase}'"
        return None

    def year_in(self, year: str, limit=24):
        """Titles '<year> in …' ('1990 in science', '1990 in the United States'), most prominent first; cached."""
        cache = getattr(self, "_year_in", None)
        if cache is None:
            cache = self._year_in = {}
        if year in cache:
            return cache[year]
        import math
        prom = getattr(self.bm25, "prominence", lambda t: 0)
        pre = f"{year} in "
        found = {}
        for key, i in self._title.items():
            if key.startswith(pre) and key not in found:
                found[key] = i
        rows = sorted(found.items(), key=lambda kv: -prom(str(self.index.titles[kv[1]])))[:limit]
        cache[year] = [str(self.index.titles[i]) for _, i in rows]
        return cache[year]

    TIME_VERBS = {"end": ["end", "ended", "ending", "ends", "finish", "finished", "over", "concluded", "conclusion", "surrender", "surrendered", "armistice", "ceasefire", "victory", "defeat", "lasted", "until"],
                  "start": ["start", "started", "begin", "began", "beginning", "outbreak", "broke", "declared", "invasion", "invaded", "launched", "founded", "established", "opened"],
                  "attack": ["attack", "attacked", "attacks", "strike", "struck", "strikes", "bombed", "bombing", "airstrike", "airstrikes", "invaded", "invasion", "raid", "fired"],
                  "die": ["died", "death", "dead", "killed", "assassinated"], "born": ["born", "birth"], "win": ["won", "victory", "winner"], "lose": ["lost", "defeat", "defeated"],
                  "fall": ["fell", "fall", "collapse", "collapsed"], "happen": ["happened", "occurred", "took place"], "land": ["landed", "landing"], "sign": ["signed", "signing", "treaty"]}

    def _time_words(self, verb):
        v = (verb or "").lower()
        for k, ws in self.TIME_VERBS.items():
            if v == k or v in ws or v.rstrip("ed") == k or v.rstrip("s") in ws:
                return set(ws)
        return {v, v.rstrip("ed"), v + "ed", v + "d"} if v else set()

    def time_answer(self, u):
        """'when ww2 finished', 'when us attacked iran': the subject's article (or, with two parties, passages that
        name both) → the sentence that carries a year and the event verb (or its synonyms). Returns (passage, why) or None."""
        import re as _re
        from .facts import SENT
        subj, verb, pat = (u.subject or "").strip(), u.action or "", (u.patient or "").strip()
        vw = self._time_words(verb)
        YEAR = _re.compile(r"\b(?:1[0-9]|20)\d\d\b")
        def best_sentence(text):
            best = None
            for sent in SENT.split(text):
                sl = sent.lower()
                if not YEAR.search(sent):
                    continue
                score = (2 if any(w in sl for w in vw) else 0) + (1 if pat and pat.lower() in sl else 0) + (1 if subj and subj.lower().split()[-1] in sl else 0)
                if best is None or score > best[0]:
                    best = (score, sent.strip())
            return best
        # 1) the subject's own article(s): walk its passages
        for name in ([subj] if subj else []) + ([pat] if pat else []):
            hit = self.by_title(name) if self._title.get(name.lower()) is not None else None
            if not hit and name:
                cands = self.title_candidates(name) if hasattr(self, "title_candidates") else []
                hit = self.by_title(str(self.index.titles[cands[0]])) if cands else None
            if not hit:
                continue
            best = None; best_p = None
            for p in self.article_passages(str(hit["title"]), limit=80):
                b = best_sentence(p["text"])
                if b and (best is None or b[0] > best[0]):
                    best, best_p = b, p
                    if b[0] >= 3:
                        break
            if best and best[0] >= 1:
                out = dict(best_p); out["text"] = best[1]; out["score"] = 95.0
                return out, f"'{hit['title']}' — the sentence with the date and '{verb or 'the event'}'"
        # 2) no article: passages that name all parties, the verb and a year
        terms = " ".join(x for x in (subj, verb, pat) if x)
        for sc, i in self.index.search(terms, k=12):
            p = self.index.passage(i)
            tl = p["text"].lower()
            if subj and subj.lower().split()[-1] not in tl:
                continue
            if pat and pat.lower().split()[-1] not in tl:
                continue
            b = best_sentence(p["text"])
            if b and b[0] >= 2:
                out = dict(p); out["text"] = b[1]; out["index"] = i; out["score"] = float(sc)
                return out, "passage naming all parties with the event and a date"
        return None

    def article_passages(self, title, limit=80):
        """All passages stored under a title: its run in every shard, the longest run first — the full article of a
        module before the introduction in the general index."""
        titles = getattr(self.index, "titles", None)
        if titles is None or not hasattr(self.bm25, "title_matches"):
            return []
        from ..retrieval import section_base
        tl = section_base(title).lower()
        same = lambda t: section_base(str(t)).lower() == tl          # "X — History" belongs to X's run
        runs, covered = [], set()
        for i in self.bm25.title_matches(clean_title(title)):             # the lookup knows titles without '(2019 film)'; `same` then keeps the right one
            if i in covered or not same(titles[i]):
                continue
            a = b = i
            while a > 0 and same(titles[a - 1]):
                a -= 1
            while b + 1 < len(titles) and same(titles[b + 1]) and b - a < 2000:
                b += 1
            covered.update(range(a, b + 1)); runs.append((a, b))
        runs.sort(key=lambda r: r[0] - r[1])
        out = []
        for a, b in runs:
            for k in range(a, b + 1):
                if len(out) >= limit:
                    return out
                p = self.index.passage(k); p["index"] = k; out.append(p)
        return out

    def _route_rest(self, u, q):
        from ..retrieval import clean_title
        o = self.opts
        attr = (u.extra or {}).get("attribute")
        if u.type == "time" and (u.subject or u.patient):
            got = self.time_answer(u)
            if got:
                return u, got[0], got[1]
        if attr == "events" and u.subject and re.fullmatch(r"(?:1[0-9]|20)\d\d", u.subject.strip()):
            # "events in 1990": the year article, then its '1990 in …' articles. The general index holds leads only,
            # so the dated events list lives in the year article's body (a full-text shard or a module); without it
            # the answer is the year's lead plus the index of '<year> in …' articles.
            year = u.subject.strip()
            hit = self.by_title(year)
            if hit:
                hit = dict(hit)
                ins = self.year_in(year)
                body = self.attribute_passage(year, "events", need_number=False)
                if body and str(body.get("title", "")) == year and body.get("text") != hit.get("text"):
                    hit["text"] = hit["text"].rstrip() + "\n\n" + body["text"]
                if ins:
                    hit["text"] = hit["text"].rstrip() + "\n\nBy field: " + "; ".join(ins)
                return u, hit, f"year article '{year}'" + ("" if body else " (lead only — the dated events section is not in this index; the '<year> in …' articles are listed)")
        if attr and u.subject and u.type != "distance":
            # "population of New York City": the article titled X (or the longest title prefix of X that is an article:
            # "new york city" -> "New York" when the city article is absent), the passage that states the attribute
            hit = self.attribute_passage(u.subject, attr, need_number=(u.type == "quantity"), alts=(u.extra or {}).get("alts"))   # "capital of X" needs a name, not a number
            if not hit and u.type == "aspect":
                # no cue sentence: the subject's own article (resolved like 'what is X' — 'nuclear energy' → Nuclear power)
                # rather than a title that happens to match the attribute words ('Pros & Cons', a film)
                try:
                    _, lead, why0 = self.route_subject(Question("definition", f"what is {u.subject}", subject=u.subject))
                except Exception:
                    lead, why0 = None, ""
                if lead is not None:
                    return u, lead, f"no sentence about the {attr} of '{lead.get('title')}' in this index (its lead is shown; {why0}); a domain shard or a collected page with that section would answer"
            if hit:
                missing = "" if self._title.get(u.subject.lower().strip()) is not None else f"no article titled '{u.subject}' in this index; "
                return u, hit, f"{missing}article '{hit['title']}' — passage stating {attr}"
            if u.type in ("aspect", "quantity") and self._title.get(u.subject.lower().strip()) is None and not self.by_name(u.subject, limit=1):
                # nothing in any shard is titled with the subject: say so instead of drifting to whatever shares a word
                return u, None, f"no article about '{u.subject}' in this index (add one in Library)"
            if u.type == "aspect" and self._title.get(u.subject.lower().strip()) is not None:
                # the article exists but its indexed text says nothing about the aspect: say so, don't drift to a namesake
                hit = self.by_title(u.subject)
                return u, hit, f"article '{hit['title']}' is indexed but its text does not state {attr} (lead-only index)"
        if u.type == "distance":
            qq = f"{u.subject} {u.patient} distance km miles"
            cands = self.retrieve(qq, max(self.candidates, 12)) + self.retrieve(f"{u.subject} {u.patient} border", 6)
            both = lambda p: 0 if all(x.lower() in str(p.get("title", "")).lower() for x in (u.subject, u.patient)) else 1
            cands = sorted(cands, key=both)
            p, ok, why = pick_by_shape(u, cands)
            return u, p, (why if ok else "no fit: " + why)
        if u.type == "instances" and u.subject:
            found = self.instances(u.subject, u.patient)
            if found:
                lines = [f"{u.subject}" + (f" for {u.patient}" if u.patient else "") + " — articles whose lead says so, most mentioned first:"]
                for t, first, n in found:
                    lines.append(f"  • {t} — {first}  [{n:,} mentions]")
                p = self.by_title(found[0][0]) or {"title": found[0][0], "text": found[0][1]}
                self._instances_text = "\n".join(lines)
                return u, p, f"{len(found)} instances by lead sentence (synonyms: {', '.join(self._last_syn[:6])})"
        if u.type == "unknown":
            # "tell abot nvidia", "nvidia?", "info nvidia": the last 1–3 content words may name an article
            words = [w for w in re.findall(r"[A-Za-z][\w.'-]*", q) if w.lower() not in ("tell", "me", "us", "about", "info", "on", "the", "a", "an", "please", "pls", "what", "is", "who", "whats", "some")]
            for n in (3, 2, 1):
                if len(words) >= n:
                    cand = " ".join(words[-n:])
                    if self._title.get(cand.lower()) is not None or (hasattr(self.bm25, "title_coverage") and self.by_name(cand, limit=1)):
                        u2 = Question("identity" if cand[:1].isupper() else "definition", q, subject=cand.lower())
                        u2.extra = {}
                        return self.route_subject(u2)
        if (u.extra or {}).get("procedure") and u.subject:
            # "how to lower blood pressure": verb + object; the object's article, sentences with the verb or a synonym
            words = u.subject.split()
            verb, obj = (words[0], " ".join(words[1:])) if len(words) > 1 else ("", u.subject)
            SYN = {"lower": ["lower", "reduc", "decreas", "control", "manag", "bring down"], "reduce": ["reduc", "lower", "decreas", "cut"], "increase": ["increas", "rais", "boost", "improv"],
                   "improve": ["improv", "increas", "enhanc", "better"], "treat": ["treat", "therap", "manag", "medic"], "prevent": ["prevent", "avoid", "reduc the risk", "protect"],
                   "calculate": ["calculat", "formula", "comput", "equal", "="], "file": ["file", "filing", "submit", "return"], "cure": ["cure", "treat"], "lose": ["lose", "loss", "reduc"],
                   "stop": ["stop", "quit", "cessation", "prevent"], "get": ["obtain", "appl", "get", "receiv"], "become": ["becom", "requir", "qualif"], "fix": ["fix", "repair", "resolv"],
                   "install": ["install", "setup", "set up"], "learn": ["learn", "stud", "cours"], "make": ["make", "prepar", "recipe"], "cook": ["cook", "prepar", "recipe"], "miss": ["miss", "forget", "skip"]}
            stems = SYN.get(verb, [verb[:5]] if verb else [])
            u.subject = obj or u.subject
            cands = self.retrieve(f"{obj} {verb}", max(self.candidates, 12)) or self.retrieve(q, self.candidates)
            own_i = self._title.get(obj.lower().strip())
            if own_i is not None:
                t0 = str(self.index.titles[own_i]); own0 = self.article_passages(t0, limit=40) or [self.by_title(t0)]
                cands = [x for x in own0 if x] + cands
            for c in cands:
                txt = c.get("text", ""); tl = str(c.get("title", "")).lower()
                ow = [w for w in re.findall(r"[a-z0-9-]+", obj.lower()) if len(w) > 2]
                for sent in re.split(r"(?<=[.!?])\s+", txt):
                    sl = sent.lower()
                    if (all(w in sl for w in ow) or all(w in tl for w in ow)) and any(st in sl for st in stems) and len(sent.split()) >= 8:
                        c2 = dict(c); c2["text"] = sent.strip(); c2["score"] = 92.0
                        return u, c2, f"procedure — '{obj}' with the action '{verb}' ({'/'.join(stems[:3])}) in {clean_title(str(c.get('title','')))}"
            if own_i is not None:
                return u, (self.article_passages(str(self.index.titles[own_i]), limit=1) or [self.by_title(str(self.index.titles[own_i]))])[0], f"procedure — no sentence in this index states how to {verb} {obj}; the article on {obj} is shown"
        if u.type in ("agent", "patient", "yesno", "time", "place", "reason") and (u.patient or u.subject):
            qq = " ".join(x for x in (u.subject, u.action, u.patient) if x)
            cands = self.retrieve(qq, self.candidates) or self.retrieve(q, self.candidates)
        else:
            cands = self.retrieve(q, self.candidates)
        # the subject's own article comes first: "what did Marie Curie discover" is answered from Marie Curie's
        # article before any passage elsewhere that merely shares the words (a collector page had won on "discover")
        own_first, own, own_title = "", [], ""
        for nm in (u.subject, u.patient):
            i = self._title.get((nm or "").lower().strip())
            if i is not None:
                own_title = str(self.index.titles[i])
                own = self.article_passages(own_title, limit=12) or [self.by_title(own_title)]
                own = [x for x in own if x]
                seen = {x.get("index") for x in own}
                cands = own + [c for c in cands if c.get("index") not in seen]
                own_first = f"article '{own_title}' first; "
                break
        cands = self._prefer_title(u, cands)
        if not o["shape_check"]:
            return u, (cands[0] if cands else None), "top-1 (shape check off)"
        p, ok, why = pick_by_shape(u, cands)
        if own and p is not None and p.get("index") not in {x.get("index") for x in own}:
            # the shape check wandered off to a passage that merely mentions the name (a school named after Marie
            # Curie): the subject's own article is the answer unless the other passage is titled with the subject too
            from ..retrieval import clean_title
            if own_title.lower() not in clean_title(str(p.get("title", ""))).lower():
                p, ok, why = own[0], False, f"no sentence of '{own_title}' states the action in this index; its lead is shown instead of a passage that only mentions the name"
        why = own_first + (why if ok else "no fit: " + why)
        if u.type in ("identity", "definition") and u.subject and self._title.get(u.subject.lower().strip()) is None:
            why = f"no article titled '{u.subject}' in this index; closest passage — " + why
        return u, p, why

    # ------------------------------------------------------------------ evidence
    def evidence(self, u, passage):
        """Records of the passage that mention the question's participants; direction verdict for (X, V, Y)."""
        if self.system is None or passage is None or not self.opts["evidence"]:
            return [], ""
        doc = self.system.run(passage["text"], "passage", upto="entities", only=self.opts["components"])
        self.last_trace = doc.trace
        an = doc.layers.get("analysis")
        if an is None:
            return [], ""
        lab = an.reg.label
        recs = [(lab[a], v, lab[p], st) for a, v, p, st, si in an.records]
        want = {w.lower() for x in (u.subject, u.patient) for w in re.findall(r"[A-Za-z]+", x or "") if len(w) > 2}
        hits = [r for r in recs if want & {w.lower() for w in re.findall(r"[A-Za-z]+", r[0] + " " + r[2])}]
        verdict = ""
        if u.action and u.subject and u.patient:
            sx = {w.lower() for w in re.findall(r"[A-Za-z]+", u.subject)}; sy = {w.lower() for w in re.findall(r"[A-Za-z]+", u.patient)}
            for a, v, p, st in recs:
                if v != u.action.lower():
                    continue
                A = {w.lower() for w in re.findall(r"[A-Za-z]+", a)}; P = {w.lower() for w in re.findall(r"[A-Za-z]+", p)}
                if sx & A and sy & P:
                    verdict = "negated" if st == "negated" else "supported"; break
                if sx & P and sy & A:
                    verdict = "reversed"
        return hits[:6], verdict

    # ------------------------------------------------------------------ answer
    def _ask_plain(self, q: str):
        """The ordinary answer path (no compare/trend/out-of-scope/explain dispatch) — used by those dispatchers."""
        self._plain_mode = True
        try:
            return self._ask(q, **getattr(self, "opts", {}))
        finally:
            self._plain_mode = False

    def ask(self, q, **kw):
        """Answer; `last_parse` describes how the question itself was read (sub-routing for paths/actions is not it)."""
        from . import dialogue
        talk, remember = kw.pop("dialogue", True), kw.pop("remember", True)     # the gym asks without touching the conversation
        asked = q
        self.opts = dict(self.DEFAULTS, max_words=self.max_words, candidates=self.candidates)
        self.opts.update({k: v for k, v in kw.items() if k in self.DEFAULTS})
        q = asked = dialogue.after_greeting(q) if talk else q
        table = self.from_tables(q, remember) if talk else None
        if table is not None:
            return table
        said = dialogue.respond(self, q) if talk else None                      # read as said first: "that is wrong" is not about "that"
        if said is None and talk and remember:
            q = dialogue.resolve(self, q)
            table = self.from_tables(q, remember) if q != asked else None
            if table is not None:
                table.why = f"read as “{q}”; " + table.why
                return table
        self.parse(q)
        first = dict(getattr(self, "last_parse", {}))
        try:
            a = said if said is not None else (dialogue.respond(self, q) if q != asked else None)
            if a is None:
                a = self._ask(q, **kw)
                note = dialogue.weak_fit(self, q, a) if talk and not str(a.why).startswith("weak fit") else ""
                if note:
                    a.text = f"{note}\n\n{a.text}"; a.why = "weak fit; " + (a.why or "")
            if q != asked:
                a.why = f"read as “{q}”; " + (a.why or "")
            if remember and a.title and a.kind != "none":
                from ..retrieval import clean_title
                self.turn = {"question": q, "title": clean_title(str(a.title)), "subject": str(first.get("subject") or "")}
            return a
        finally:
            self.last_parse = first

    def from_tables(self, q, remember):
        """An exact value from the Data tab (tables.py), or None when the question is not completely understood."""
        if getattr(self, "tables", None) is None or not self.opts.get("tables", True):
            return None
        try:
            got = self.tables.answer(q)
        except Exception as e:
            print(f"[tables] {type(e).__name__}: {e}", flush=True); return None
        if got is None:
            return None
        text, title, why, _ = got; self.last_parse = {}
        if remember:
            names = [k for k, c in self.tables.find_countries(" " + q.lower().strip(" ?.!") + " ")[0]] if self.tables.file("world-economy") else []
            self.turn = {"question": q, "title": title, "subject": self.tables.subject or (names[0] if len(names) == 1 else title)}
        return Answer(text, "table", "value", title, "data table: " + why)

    def _ask(self, q, **opts):
        self.opts = dict(self.DEFAULTS, max_words=self.max_words, candidates=self.candidates)
        self.opts.update({k: v for k, v in opts.items() if k in self.DEFAULTS})
        self.last_trace = []
        self._instances_text = ""; self._last_syn = []
        local = answer_local(q, self.wn) if self.opts["exact"] else None
        if local is not None:
            return Answer(local, "exact", understand(q).type)
        u_pre = understand(q)
        if u_pre.type == "pathway" and self.index is not None and self.system is not None:
            from .synth import Synthesizer, Pathfinder
            syn = Synthesizer(self.index, self.system, k_articles=int(self.opts.get("articles", 16)), per_article_words=max(self.opts["max_words"], 120), title_map=self._title)
            r = Pathfinder(syn).run(u_pre.subject, u_pre.patient)
            self.last_synthesis = r
            return Answer(Pathfinder(syn).render(r), "synthesis", "pathway", f"{len(r['read'])} articles",
                          f"{len(r['direct'])} direct statements, {len(r['paths'])} two-hop paths via {len(r['intermediates'])} intermediates")
        if self.opts.get("mode") == "synthesize" and self.index is not None and self.system is not None:
            from .synth import Synthesizer
            syn = Synthesizer(self.index, self.system, k_articles=int(self.opts.get("articles", 16)), per_article_words=max(self.opts["max_words"], 120), title_map=self._title)
            # resolve a bare name to the article it means ("einstein" -> Albert Einstein) with the passage route first
            subject = None
            try:
                u0, p0, _ = self.route(q)
                from ..retrieval import clean_title
                if p0 is not None and u0.subject:
                    t = clean_title(str(p0.get("title", "")))
                    if all(w in t.lower() for w in u0.subject.lower().split() if len(w) > 2):
                        subject = t
                elif p0 is not None:
                    # a bare name ("new york city"): the routed article is the subject when its title is the question
                    t = clean_title(str(p0.get("title", "")))
                    qn = re.sub(r"[^a-z0-9 ]+", " ", q.lower()).split()
                    if t.lower().split() == qn or self._title.get(" ".join(qn)) is not None:
                        subject = t if t.lower().split() == qn else str(self.index.titles[self._title[" ".join(qn)]])
            except Exception:
                pass
            res = syn.synthesize(q, components=self.opts["components"], subject=subject)
            self.last_synthesis = res
            self.last_trace = getattr(self.system, "last_trace", [])
            n_ag, n_si = len(res["agreed"]), len(res["single"])
            ev = [(s.subject, s.action, s.obj, "negated" if s.status == "negated" else "asserted") for s in (res["agreed"] + res["single"])[:6]]
            ans_path = {}
            try:
                if res.get("subject") and self.by_title(res["subject"]):
                    ans_path = self.concept_path(str(self.by_title(res["subject"])["title"]))
            except Exception:
                pass
            summary = ""
            try:
                from .summarizer import default_scorer, render as _srender
                sc = getattr(self, "summarizer", None) or default_scorer(getattr(self, "models_dir", None))
                self.summarizer = sc
                pas = [p for p in syn.passages(q, subject or None)][:60]
                got = sc.summarize(q, [{"title": str(p.get("title", "")), "text": p["text"], "tier": self.index.tier_of_title(str(p.get("title", ""))) if hasattr(self.index, "tier_of_title") else 2} for p in pas], k=5)
                if got:
                    summary = "Summary (extract, " + ("trained" if sc.idf else "prior") + " scorer):\n" + _srender(got) + "\n\n"
            except Exception:
                summary = ""
            return Answer(summary + syn.render(res), "synthesis", res["type"], f"{len(res['articles'])} articles",
                          f"{n_ag} statements agreed across articles, {n_si} single-source" + (f", {len(res['disputed'])} disputed" if res["disputed"] else ""), ev,
                          path=ans_path, actions=self.actions(res.get("subject") or ""))
        u_c = self.parse(q)
        if u_c.type == "out_of_scope" and not getattr(self, "_plain_mode", False):
            return self.out_of_scope(u_c)
        if u_c.type == "compare" and u_c.subject and u_c.patient:
            return self.compare(u_c)
        if u_c.type == "trend" and u_c.subject:
            return self.trend(u_c)
        if (u_c.extra or {}).get("intent") in ("explain", "summarize") and u_c.type in ("definition", "identity") and not getattr(self, "_plain_mode", False):
            return self.explain(u_c)
        u, p, why = self.route(q)
        if self.opts.get("reader", True) and not getattr(self, "_plain_mode", False):
            got = self.read_best(q, u, p, why)
            if got is not None:
                return got
        if p is None:
            return Answer("No passage found." + (f" {why}" if why else ""), "none", u.type, "", why or "")
        if u.type == "instances" and getattr(self, "_instances_text", ""):
            txt, self._instances_text = self._instances_text, ""
            return Answer(txt, "instances", u.type, p.get("title", ""), why)
        if self.opts.get("senses") and u.type in ("identity", "definition") and u.subject and not str(why).startswith("acronym"):
            senses = self.senses(u.subject, p)
            if len(senses) >= 2:
                lines = [f"'{u.subject}' has several prominent senses:"]
                for t, first, n in senses:
                    lines.append(f"  • {t} — {first}  [{n:,} mentions]")
                top = senses[0][0]
                extra = self.key_facts(top) if self.opts.get("enrich") else ""
                if extra:
                    lines.append(f"Key facts, {top}: {extra}")
                return Answer("\n".join(lines), "senses", u.type, top, f"{len(senses)} senses by prominence; say which one for more")
        ev, verdict = self.evidence(u, p)
        if self.generate is not None and self.opts["writer"]:
            from ..retrieval import format_rag_user
            text = self.generate(format_rag_user([p], q)).strip()
        else:
            text = self._plain(u, p, ev, verdict)
        if self.opts.get("enrich") and u.type in ("identity", "definition") and p.get("title"):
            extra = self.key_facts(str(p["title"]))
            if extra:
                text = f"{text}\nKey facts: {extra}"
        ans = Answer(text, "passage", u.type, p.get("title", ""), why, ev, verdict)
        if self.opts.get("enrich") and p.get("title"):
            try:
                ans.path = self.concept_path(str(p["title"]))
                ans.actions = self.actions(str(p["title"]))
            except Exception:
                pass
        return ans

    READER_FLOOR = 0.62          # below this the best sentence covers too little of the question to be shown as an answer

    def read_best(self, q, u, p, why):
        """The sentence that answers the question (pick.py), read from the whole chosen article and the twelve best
        passages of the index — instead of the first sentence of one passage. None: the usual answer is the right kind
        (a definition from its own article, a stated attribute, a list, a learned answer)."""
        from . import pick
        why = str(why or "")
        stated = "passage stating" in why or "the sentence with" in why or "office article" in why or "procedure — '" in why or why.startswith("learned")
        if "passage stating" in why and getattr(self, "picker", None) is not None and self.opts.get("picker", True) and p is not None:
            # the rule found A passage with the word; if its sentence does not say what was asked ("Japan is an island country" for its capital), or the article is another one
            # ("The Telephone Cases" for the telephone), the trained picker and reader choose
            from .dialogue import missing_words
            try: said = self._plain(u, p, *self.evidence(u, p))
            except Exception: said = p.get("text", "")
            stated = "no article titled" not in why and not missing_words(q, f"{p.get('title', '')} {said}")
        own_def = u.type in ("identity", "definition") and u.subject and "no article titled" not in why and "no fit" not in why and not (getattr(self, "picker", None) is not None and ("sense by context" in why or "most prominent" in why))
        if u.type in ("instances", "pathway", "distance", "exact") or stated or own_def or "events" in str((u.extra or {}).get("attribute")):
            return None
        if getattr(self, "_idf", None) is None or self._idf[0] is not self.index:
            self._idf = (self.index, pick.Idf(self.index))
        if getattr(self, "picker", None) is not None and self.opts.get("picker", True):
            try:
                ans = self.read_picked(q, u, p)
                if ans is not None:
                    return ans
            except Exception as e:                      # the picker is a help, never a reason to fail
                print(f"[picker] {type(e).__name__}: {e}", flush=True)
        pool, seen = [], set()
        def add(x, prior):
            key = (str(x.get("title", "")), x.get("text", "")[:80])
            if key not in seen:
                seen.add(key); x = dict(x); x["prior"] = prior; pool.append(x)
        hits = self.index.search(q, k=12)
        top = hits[0][0] if hits else 1.0
        for sc, j in hits:
            x = self.index.passage(j); x["index"] = j; add(x, 0.15 * sc / top)
        names = [n for n in (u.subject, u.patient) if n and self._title.get(n.lower().strip()) is not None][:2]
        titles = [str(self.index.titles[self._title[n.lower().strip()]]) for n in names]
        if p is not None and p.get("title"):
            titles.append(clean_title(str(p["title"])))
        titles += [clean_title(str(x["title"])) for x in pool[:2]]            # the full text of the best hits too
        for t in list(dict.fromkeys(titles))[:4]:
            for x in self.article_passages(t, limit=400):
                add(x, 0.12)
        got = pick.best(q, pool, self._idf[1], top=1)
        if not got:
            return None
        score, sent, src = got[0]
        ans = Answer(f"{sent}", "passage", u.type, clean_title(str(src["title"])), f"best sentence of {len(pool)} passages (score {score:.2f}, looking for: {pick.wants(q) or 'a statement'})")
        # doubt is shown when a third of the question is never mentioned, or the kind of thing asked for (a date, a
        # person, a number …) is not in the sentence
        from .dialogue import missing_words, content
        want = pick.wants(q)
        lost = missing_words(q, f"{ans.title} {sent}")
        absent = bool(want) and pick.shape(want, sent, {w.strip("'’.") for w in re.findall(r"[a-z0-9'’.-]+", q.lower())}) < 0.5
        if score < self.READER_FLOOR or absent or len(lost) >= 0.34 * max(1, len(content(q))):
            ans.why = "weak fit; " + ans.why
            about = f" It says nothing about {', '.join(f'“{w}”' for w in lost[:3])}." if lost else ""
            ans.text = f"I'm not sure about this one.{about} The closest I found:\n\n{sent}"
        try:
            if self.opts.get("enrich"):
                ans.path = self.concept_path(ans.title); ans.actions = self.actions(ans.title)
        except Exception:
            pass
        return ans

    SURE = 4.0                   # picker score of a sentence from which it is stated without a warning (docs/PICKER.md)

    def read_picked(self, q, u, p):
        """The trained picker (rerank.py) chooses: first the three best of the ~20 passages found, then the sentence."""
        from . import pick
        from ..retrieval import section_base
        from .dialogue import missing_words, content
        from .reading import from_library
        pool, seen = [], set()
        def add(x):
            text = re.sub(r"\s+", " ", x.get("text", "")).strip()[:700]; title = section_base(str(x.get("title", ""))); key = (title, text[:120])       # with "(2019 film)", as the picker was trained
            if text and key not in seen:
                seen.add(key); pool.append(dict(x, title=title, text=text))
        wide, lib = getattr(self, "reading", None) or {}, getattr(self, "library", None)          # reading.py: more passages to choose from, and a separate library
        first, near = wide.get("search") or 20, wide.get("article") or 8
        for sc, j in self.index.search(q, k=2 * first):
            x = self.index.passage(j); x["index"] = j; add(x)
            if len(pool) == first:
                break
        if lib is not None:
            for sc, j in lib.search(q, k=wide["library"]):
                add(dict(lib.passage(j), _library=1))
        if p is not None and p.get("text"):
            add(p)
        # the article named in the question may hold the answer further down: its few closest passages come along
        for t in [str(self.index.titles[self._title[n.lower().strip()]]) for n in (u.subject, u.patient) if n and self._title.get(n.lower().strip()) is not None][:2]:
            arts = self.article_passages(t, limit=200)
            for _, _, x in (pick.best(q, arts, self._idf[1], top=6) if len(arts) > 6 else [(0, "", y) for y in arts]):
                add(x)
        if pick.wants(q) == "age" and u.subject:                                   # "how old is the earth" → the article Age of Earth
            sub = re.sub(r"^the ", "", u.subject.lower().strip())
            for t in (f"age of {sub}", f"age of the {sub}"):
                if self._title.get(t) is not None:
                    for x in self.article_passages(str(self.index.titles[self._title[t]]), limit=4):
                        add(x)
        live = getattr(self, "live", None) if self.opts.get("live", True) else None
        if live is not None:                                                       # Wikipedia's own search, whole articles
            for t in live.search(q):
                arts = live.read(t)
                for _, _, x in (pick.best(q, arts, self._idf[1], top=8) if len(arts) > 8 else [(0, "", y) for y in arts]):
                    add(x)
        if not pool:
            return None
        s = self.picker.scores(q, [(x["title"], x["text"]) for x in pool])
        if self.opts.get("deep", True):
            # the right article is often found by the wrong paragraph: look through the whole of the two best articles
            best, n0 = [], len(pool)
            for i in sorted(range(n0), key=lambda i: -s[i]):
                if pool[i]["title"] not in best:
                    best.append(pool[i]["title"])
                if len(best) == (wide.get("articles") or 2):
                    break
            for t in best:
                arts = [dict(x, title=section_base(str(x.get("title", "")))) for x in self.article_passages(t, limit=400)]
                if live is not None and len(arts) < 8 and not PRIVATE(q):              # only the beginning is stored: read the rest
                    arts = live.read(t) or arts
                for A in (arts, [dict(x, _library=1) for x in from_library(lib, t)] if lib is not None else []):
                    for _, _, x in (pick.best(q, A, self._idf[1], top=near) if len(A) > near else [(0, "", y) for y in A]):
                        add(dict(x, _article=1))
            if len(pool) > n0:
                s = list(s) + self.picker.scores(q, [(x["title"], x["text"]) for x in pool[n0:]])
        rd = getattr(self, "span_reader", None) if self.opts.get("spans", True) else None
        if rd is not None:                                                         # the trained reader marks the answer itself
            top = sorted(range(len(pool)), key=lambda i: -s[i])[:wide.get("read") or 20]; weigh = __import__("gramlab.system.choose", fromlist=["scores"]) if wide.get("choose") else None
            got = rd.answer(q, [(pool[i]["title"], pool[i]["text"]) for i in top], [s[i] for i in top], **({"chooser": weigh, "library": [pool[i].get("_library") for i in top], "article": [pool[i].get("_article") for i in top]} if weigh else {}))
            if got and got["words"] and len(got["sentence"].split()) >= 3:
                src, sent, words = pool[top[got["index"]]], got["sentence"], got["words"]; short = words.lower() not in src["title"].lower() or len(sent.split()) > 12
                ans = Answer(f"{words[0].upper() + words[1:]}\n\n{sent}" if short and len(words) < .7 * len(sent) else sent, "passage", u.type, src["title"], f"answer reader: marked in the best of {len(pool)} passages (score {got['score']:.1f})" + (", read online in Wikipedia" if src.get("online") else ""))
                if not got["sure"]:
                    lost = missing_words(q, f"{ans.title} {sent}"); ans.why = "weak fit; " + ans.why; ans.text = "I'm not sure about this one." + (f" It says nothing about {', '.join(f'“{w}”' for w in lost[:3])}." if lost else "") + f" The closest I found:\n\n{sent}"
                return ans
        order = sorted(range(len(pool)), key=lambda i: -s[i])[:3]
        want = pick.wants(q); qw = {w.strip("'’.") for w in re.findall(r"[a-z0-9'’.-]+", q.lower())}; lines = []
        for i in order:
            lines += [(pool[i], x, s[i]) for x in pick.sentences(pool[i]["text"]) if len(x.split()) >= 4]
        if not lines:
            return None
        z = self.picker.scores(q, [(x["title"], y) for x, y, _ in lines], batch=16); fit = [pick.shape(want, y, qw) for _, y, _ in lines]
        # a question about now is not answered by what somebody once believed ("Kelvin estimated in 1864 …")
        old = [3.0 if re.match(r"^(?:how|what|which|where) .*\b(?:is|are|does|do)\b", q.lower()) and re.search(r"\b1[0-8]\d\d\b", y) and re.search(r"\b(?:estimat|believ|thought|suppos|calculat|assum|propos|claim)", y) else 0.0 for _, y, _ in lines]
        j = max(range(len(lines)), key=lambda i: z[i] + 2 * fit[i] - old[i] + 0.5 * (lines[i][2] - s[order[0]])); src, sent, _ = lines[j]
        ans = Answer(sent, "passage", u.type, src["title"], f"article picker: best sentence of {len(pool)} passages (score {z[j]:.1f}, looking for: {want or 'a statement'}){', read online in Wikipedia' if src.get('online') else ''}")
        lost = missing_words(q, f"{ans.title} {sent}")
        if z[j] < self.SURE or (want and fit[j] < 0.5) or (z[j] < self.SURE + 1.5 and len(lost) >= 0.34 * max(1, len(content(q)))):
            ans.why = "weak fit; " + ans.why
            about = f" It says nothing about {', '.join(f'“{w}”' for w in lost[:3])}." if lost else ""
            ans.text = f"I'm not sure about this one.{about} The closest I found:\n\n{sent}"
        try:
            if self.opts.get("enrich"):
                ans.path = self.concept_path(ans.title); ans.actions = self.actions(ans.title)
        except Exception:
            pass
        return ans

    def wordnet_expansions(self, acr):
        """RAM → ['random-access memory', 'random access memory', 'read/write memory']: WordNet's multi-word lemmas
        for an acronym — the expansions a dictionary gives, independent of what BM25 happens to rank."""
        wn = getattr(self, "wn", None)
        a = acr.lower().strip()
        if wn is None or not (2 <= len(a) <= 6 and a.isalpha()):
            return []
        out = []
        for pos in ("n", "v", "a"):
            for off in wn.synsets(a, pos):
                try:
                    names = wn.lemmas(pos, off)
                except Exception:
                    continue
                for nm in names:
                    nm2 = nm.replace("_", " ")
                    words = re.findall(r"[A-Za-z][A-Za-z']*", nm2)
                    if len(words) >= 2 and "".join(w[0] for w in words).lower() == a and nm2 not in out:
                        out.append(nm2)
        return out

    def _sense_pool(self, name, limit=8):
        """Candidate articles for a name: exact title, WordNet expansions, acronym expansions, namesakes — each as
        (passage, how)."""
        from ..retrieval import clean_title
        out, seen = [], set()
        for exp in self.wordnet_expansions(name):
            if self._title.get(exp.lower()) is not None:
                p = self.by_title(exp)
                if p is not None:
                    t = str(p.get("title", ""))
                    if t not in seen:
                        seen.add(t); out.append((p, f"WordNet: {name.upper()} = {exp}"))
        def add(p, how):
            if p is None:
                return
            t = str(p.get("title", ""))
            if t in seen:
                return
            seen.add(t); out.append((p, how))
        names = [name.lower().strip()]
        if names[0].endswith("s") and len(names[0]) > 3 and self._title.get(names[0][:-1]) is not None:
            names.append(names[0][:-1])                       # stocks → Stock, bonds → Bond
        for nm in names:
            if self._title.get(nm) is not None:
                add(self.by_title(nm), "title")
        for p in (self.by_acronym(name, all_hits=True) or [])[:limit]:
            add(p, "acronym expansion")
        # disambiguated titles of the same name: "Stock (finance)", "Bond (finance)", "Mercury (planet)"
        titles = getattr(self.index, "titles", None)
        if hasattr(self.bm25, "title_coverage") and titles is not None:
            from ..retrieval import analyze
            prom = getattr(self.bm25, "prominence", lambda t: 0)
            for nm in names:
                terms = [t for t in analyze(nm) if len(t) > 1]
                if not terms:
                    continue
                cov = self.bm25.title_coverage(terms)
                dis = [i for i, c in cov.items() if c >= 0.3 and str(titles[i]).lower().startswith(nm + " (")]
                seen_t = set()
                dis = [i for i in dis if not (str(titles[i]) in seen_t or seen_t.add(str(titles[i])))]
                dis.sort(key=lambda i: -prom(str(titles[i])))
                for i in dis[:limit]:
                    add(self.by_title(str(titles[i])), "title (disambiguated)")
        for p in self.by_name(name, limit=limit):
            add(p, "namesake")
        return out

    def _compare_sides(self, a, b):
        """Pick one article per side so that the two fit each other: among each side's candidate senses, the pair
        whose leads share the most content words wins (RAM/ROM → the two kinds of computer memory, not a poet and an
        album). Falls back to the usual single-subject route when no pair shares anything."""
        from .questions import Question
        from ..retrieval import analyze
        STOPW = {"the", "and", "of", "in", "for", "with", "that", "which", "from", "into", "is", "was", "are", "were", "by", "to", "on", "as", "at", "or", "an", "a", "its", "it", "also", "be", "been", "has", "have", "had", "his", "her", "their", "one", "two", "first", "second", "new", "used", "use"}
        pools = [self._sense_pool(a), self._sense_pool(b)]
        def bag(p):
            return set(w for w in analyze(p.get("text", "")[:900]) if len(w) > 3 and w not in STOPW)
        best = None
        import math
        prom = getattr(self.bm25, "prominence", lambda t: 0)
        # rarity of a shared word from the BM25 matrix (album/released/band are common and prove little;
        # memory/semiconductor/volatile are rare and prove a lot)
        shards = getattr(self.bm25, "shards", None)
        base = getattr(shards[0][1], "bm25", shards[0][1]) if shards else self.bm25
        W, vocab = getattr(base, "W", None), getattr(base, "vocab", None)
        n_docs = float(W.shape[0]) if W is not None else 1e6
        def rarity(w):
            if W is None or vocab is None or w not in vocab:
                return 1.0
            c = vocab[w]; df = W.indptr[c + 1] - W.indptr[c]
            return max(0.2, math.log((n_docs + 1) / (df + 1)) / 8.0)
        # the corpus's own context: words of passages that mention both names together ("stocks and bonds" passages
        # talk about finance, not about punishment devices and GNOME tools) — each candidate is scored against it
        ctx = set()
        try:
            wa_re = re.compile(r"\b" + re.escape(a) + r"s?\b", re.I); wb_re = re.compile(r"\b" + re.escape(b) + r"s?\b", re.I)
            n_ctx = 0
            for pp in self.retrieve(f"{a} {b}", 24):
                txt = pp.get("text", "")
                if wa_re.search(txt) and wb_re.search(txt):
                    ctx |= set(w for w in analyze(txt[:1200]) if len(w) > 3 and w not in STOPW); n_ctx += 1
                if n_ctx >= 8:
                    break
        except Exception:
            ctx = set()
        ctx_note = ""
        if pools[0] and pools[1]:
            bags = [[(p, how, bag(p), math.log1p(prom(p["title"]))) for p, how in pool] for pool in pools]
            for pa, ha, wa, ra in bags[0]:
                for pb, hb, wb, rb in bags[1]:
                    shared = wa & wb
                    overlap = sum(rarity(w) for w in shared)
                    cfit = sum(rarity(w) for w in (wa & ctx)) + sum(rarity(w) for w in (wb & ctx)) if ctx else 0.0
                    # the thing itself (exact title, acronym expansion) beats a namesake; prominence (how often the
                    # title is mentioned across the index) weighs in, so two obscure albums lose to the two memories
                    # prominence counts only for the thing itself: a namesake's count is inflated by the bare word
                    sc = overlap + 0.5 * cfit + sum(1.0 for h in (ha, hb) if h != "namesake") - sum(2.0 for h in (ha, hb) if h == "namesake") + 0.3 * ((ra if ha != "namesake" else 0) + (rb if hb != "namesake" else 0))
                    qualifies = len(shared) >= 2 or (overlap >= 0.5 and ha != "namesake" and hb != "namesake") or cfit >= 2.0
                    if qualifies and (best is None or sc > best[0]):
                        best = (sc, pa, ha, pb, hb, sorted(shared, key=lambda w: -rarity(w))[:6], len(shared), round(overlap, 2), round(cfit, 2))
        if best:
            sc, pa, ha, pb, hb, shared, _, ov, cf = best
            why = f"senses chosen to fit each other (leads share: {', '.join(shared) or '—'}; overlap {ov}; fit with passages naming both {cf})"
            return [(a, pa, f"{ha}; {why}"), (b, pb, f"{hb}; {why}")]
        sides = []
        for name in (a, b):
            nm = name.lower().strip()
            if nm.endswith("s") and len(nm) > 3 and self._title.get(nm[:-1]) is not None and self._title.get(nm) is None:
                nm = nm[:-1]                                   # bonds → Bond when only the singular is an article
            uu = Question("definition", f"what is {nm}", subject=nm)
            try:
                _, hit, why = self.route_subject(uu)
            except Exception:
                hit, why = None, ""
            sides.append((name, hit, why))
        return sides

    METRIC_WORDS = ("rent", "rents", "price", "prices", "revenue", "sales", "income", "profit", "population", "inflation", "unemployment",
                    "gdp", "wage", "wages", "salary", "tax", "taxes", "rate", "rates", "cost", "costs", "debt", "deficit", "exports", "imports",
                    "temperature", "emissions", "enrollment", "employment", "output", "production", "yield", "market", "value", "valuation",
                    "cap", "shares", "stock", "funds", "assets", "deposits", "loans", "mortgage", "housing", "construction", "permits", "vacancy")

    def _split_metric(self, phrase: str):
        """'new york rent price' → ('new york', 'rent price'); 'nvidia revenue' → ('nvidia', 'revenue'); the longest
        article-titled prefix is the subject, the rest the metric; otherwise trailing metric words are the metric."""
        words = phrase.lower().split()
        for cut in range(len(words), 0, -1):
            head = " ".join(words[:cut]); tail = " ".join(words[cut:])
            if self._title.get(head) is not None and (tail == "" or any(w in self.METRIC_WORDS for w in tail.split())):
                return head, tail
        for cut in range(1, len(words)):
            if words[cut] in self.METRIC_WORDS:
                return " ".join(words[:cut]), " ".join(words[cut:])
        return phrase, ""

    def trend(self, u):
        """'analyze new york rent price increasing over last 5 years': dated numbers about the subject's metric from
        every shard, direction first → last, each point with its sentence and source; when the index holds no numbers,
        the dated sentences that mention the subject and the metric, in year order; never a namesake."""
        from . import series
        from ..retrieval import clean_title
        subject, metric = self._split_metric(u.subject)
        years = int((u.extra or {}).get("years") or 0)
        rows = series.collect_query(self, subject, metric or subject, k=80, years=years)
        own = []
        try:
            own = series.collect(self, [subject], metric)[:40] if metric else []
            for r in own:
                r["year"] = int(r["sort"][:4]) if r.get("sort") else 0; r["label"] = r.get("date") or r.get("sort")
            if years and own:
                latest = max(r["year"] for r in own if r["year"]) if any(r["year"] for r in own) else 0
                own = [r for r in own if r["year"] and r["year"] >= latest - years]
        except Exception:
            own = []
        seen = {(r["metric"], r["sort"], round(r["value"], 6)) for r in rows}
        rows += [r for r in own if (r["metric"], r["sort"], round(r["value"], 6)) not in seen]
        span = f" over the last {years} years of what the index holds" if years else ""
        if rows:
            ys = [r["year"] for r in rows if r.get("year")]
            note = f"Latest dated value in the index: {max(ys)}." if ys else ""
            text = f"{subject.title()} — {metric or 'figures'}{span}: {len(rows)} dated values from {len(set(r['source'] for r in rows))} source(s). {note}\n" + series.trend_text(rows, subject, metric, years)
            ans = Answer(text, "trend", "trend", f"{subject} {metric}".strip(), f"trend — numbers with a year from passages naming '{subject}' and '{metric}' across all shards; direction = first vs last value per metric")
            try:
                ans.actions = [{"kind": "chart", "label": f"chart {metric or subject}", "subject": subject, "metric": metric}] + (self.actions(subject) or [])
            except Exception:
                pass
            return ans
        # no numbers: dated sentences, by year
        sw = [w for w in re.findall(r"[a-z0-9-]+", subject.lower()) if len(w) > 2]
        mw = [w for w in re.findall(r"[a-z0-9-]+", metric.lower()) if len(w) > 2]
        found = []
        for p in self.retrieve(f"{subject} {metric}", 60) or []:
            t = str(p.get("title", "")); tl = clean_title(t).lower()
            for sent in re.split(r"(?<=[.!?])\s+", p.get("text", "")):
                sl = sent.lower()
                ym = re.search(r"\b(19|20)\d\d\b", sent)
                if ym and (all(w in tl for w in sw) or all(w in sl for w in sw)) and (not mw or any(w in sl for w in mw)):
                    found.append((int(ym.group(0)), sent.strip(), clean_title(t)))
        found.sort(key=lambda x: x[0])
        uniq, seen_s = [], set()
        for y, sent, t in found:
            if sent[:80] in seen_s:
                continue
            seen_s.add(sent[:80]); uniq.append((y, sent, t))
        if years and uniq:
            latest = uniq[-1][0]; uniq = [x for x in uniq if x[0] >= latest - years]
        if uniq:
            text = f"No numeric series for '{metric or subject}' in the index; what it says about {subject} {metric} by year:\n" + "\n".join(f"  • {y}: {sent[:220]} [{t}]" for y, sent, t in uniq[-8:])
            return Answer(text, "trend", "trend", f"{subject} {metric}".strip(), "trend — no dated numbers found; dated sentences naming subject and metric, in year order")
        return Answer(f"The index has no dated figures or sentences about {subject} {metric}. The Wikipedia dump is from 2022; a collector project or an uploaded module with recent figures would fill this.", "none", "trend", "", "trend — nothing dated found")

    def out_of_scope(self, u):
        """Requests this system is not built for — writing, translation, recommendations — are named as such, and the
        factual part that can be answered is answered: 'should I invest in Nvidia' → what the index holds on Nvidia."""
        kind = (u.extra or {}).get("kind", "generation")
        obj = re.sub(r"^(?:a |an |the |some |me |my )+", "", (u.subject or "").strip())
        obj = re.sub(r"^(?:good |great |best |nice )+", "", obj)
        obj = re.sub(r"\s+(?:to|for|about|on)\s+.*$", "", obj) if kind == "generation" else re.sub(r"^(?:invest in|buy|sell|read|use|learn|take)\s+", "", obj)
        heads = {"generation": "Writing new text is not my strength — I look things up and cite the source.",
                 "translation": "Translating is not something I can do.",
                 "recommendation": "I don't give recommendations — I can show what sources state and leave the choice to you."}
        text = heads.get(kind, heads["generation"])
        why = f"out of scope ({kind})"
        # the factual residue: an article on the object of the request
        sub = obj.strip()
        if sub and self._title.get(sub.lower()) is not None or (sub and len(sub.split()) <= 4):
            try:
                a = self._ask_plain(f"tell me about {sub}") if sub else None
            except Exception:
                a = None
            if a is not None and a.kind not in ("none",):
                text += f"\n\nHere is what I found on {sub}:\n{a.text}"
                why += f"; facts on '{sub}' from {a.title}"
                ans = Answer(text, "out_of_scope", "out_of_scope", a.title, why)
                ans.path, ans.actions = getattr(a, "path", None), getattr(a, "actions", None)
                return ans
        text += " Ask for facts — 'what is X', 'X vs Y', 'how has X changed since 2019', 'side effects of X' — and it will answer with sources."
        return Answer(text, "out_of_scope", "out_of_scope", "", why)

    def explain(self, u):
        """'explain X', 'summarize X', 'give me an overview of X': the usual article answer plus a traceable summary of
        the article's most important sentences (style notes such as 'in simple terms' pick shorter sentences)."""
        a = self._ask_plain(f"tell me about {u.subject}" if u.type == "definition" else f"who is {u.subject}")
        if a is None or a.kind == "none":
            return a
        try:
            from .summarizer import default_scorer
            from .synth import Synthesizer
            from ..retrieval import section_base
            sc = getattr(self, "summarizer", None) or default_scorer(getattr(self, "models_dir", None)); self.summarizer = sc
            name = section_base(str(a.title))
            syn = Synthesizer(self.index, getattr(self, "system", None), title_map=self._title, k_articles=6, per_article_words=100000)
            ps = syn.passages(u.subject, subject=name)[:60]
            k = 3 if (u.extra or {}).get("style") else 5
            items = sc.summarize(u.subject, [{"title": str(p.get("title", "")), "text": p.get("text", "")} for p in ps], k=k)
            style = (u.extra or {}).get("style")
            if style:
                items = sorted(items, key=lambda it: len(it["sentence"].split()))[:k]
                items = sorted(items, key=lambda it: it.get("order", 0))
            if items:
                a.text = a.text.rstrip() + f"\n\nSummary ({'short, ' + style if style else str(k) + ' key sentences'}; traceable extract):\n" + "\n".join(f"  • {it['sentence']} [{it.get('title', name)}]" for it in items)
                a.why = (a.why or "") + f"; {'summary' if (u.extra or {}).get('intent') == 'summarize' else 'explanation'} = top-{len(items)} sentences by the trained scorer"
        except Exception as e:
            a.why = (a.why or "") + f"; summary unavailable ({e})"
        return a

    CONTRAST = re.compile(r"\b(?:unlike|whereas|while|in contrast|by contrast|differs?|different|difference|compared (?:to|with)|rather than|as opposed to|instead of|however|on the other hand)\b", re.I)

    def compare(self, u):
        """'difference between X and Y': each side's own article (definition sentence), what they have in common (the
        is-a head of each definition), and the sentences in either article that set one against the other."""
        from .questions import Question
        from .facts import first_sentence, SENT
        from ..retrieval import clean_title
        fsents = lambda txt: [x.strip() for x in SENT.split(txt.strip()) if x.strip()]
        sides = self._compare_sides(u.subject, u.patient)
        if any(h is None for _, h, _ in sides):
            missing = [n for n, h, _ in sides if h is None]
            return Answer(f"No article found for {', '.join(missing)}.", "none", "compare", "", "compare: one side unresolved")
        heads, lines, titles, defs = [], [], [], []
        for name, hit, why in sides:
            t = clean_title(str(hit["title"])); titles.append(t)
            arts = self.article_passages(str(hit["title"]), limit=40) or [hit]
            body = " ".join(x.get("text", "") for x in arts)
            d = first_sentence(arts[0].get("text", hit["text"]), limit=400); defs.append((t, d, body))
            m = (re.search(r"\b(?:is|are|was|were)\s+(?:a|an|the)?\s*([a-z][a-z\- ,]{2,120}?)(?:\s+(?:that|which|who|whose|concerned|used|developed|designed|named|located|based)\b|[.;:]|$)", d, re.I)
                 or re.search(r"\bconsists?\s+of\s+(?:all\s+)?(?:the\s+)?([a-z][a-z\- ,]{2,80}?)(?:\s+(?:that|which|by|of)\b|[.;:]|$)", d, re.I))
            head = re.sub(r"\s+", " ", m.group(1)).strip(" ,").lower() if m else ""
            head = re.sub(r"\s+(?:under|in|of|for|with|by|to|on|at|from|as)$", "", head)       # "security under" → "security"
            if re.fullmatch(r"[a-z]+ed", head) or head in ("divided", "known", "called", "defined", "considered"):
                head = ""                                                                      # "is divided" is not a kind
            heads.append(head)
            lines.append(f"{t}: {d}")
        common = ""
        if heads[0] and heads[1]:
            stop = {"the", "and", "of", "in", "for", "with", "that", "which", "from", "into", "study", "type", "kind", "form"}
            wa = [w for w in re.findall(r"[a-z][a-z-]+", heads[0]) if w not in stop]; wb = set(w for w in re.findall(r"[a-z][a-z-]+", heads[1]) if w not in stop)
            shared = [w for w in wa if w in wb]
            if heads[0] == heads[1]:
                common = f"Both are {heads[0]}s." if not heads[0].endswith("s") else f"Both are {heads[0]}."
            elif shared:
                common = f"Common ground: {' '.join(shared)} — {titles[0]} is {heads[0]}; {titles[1]} is {heads[1]}."
            else:
                common = f"Different kinds of thing: {titles[0]} is {heads[0]}; {titles[1]} is {heads[1]}."
        # sentences that mention the other side, contrast cues first
        contrasts = []
        for i, (t, d, body) in enumerate(defs):
            other = defs[1 - i][0].lower(); other_words = [w for w in re.findall(r"[a-z]{3,}", other) if w not in ("the", "and")]
            for sent in fsents(body)[:400]:
                sl = sent.lower()
                if len(sent.split()) < 6 or sent == d:
                    continue
                mentions = other in sl or (other_words and all(w in sl for w in other_words))
                if mentions and (self.CONTRAST.search(sent) or len(contrasts) < 2):
                    contrasts.append((0 if self.CONTRAST.search(sent) else 1, t, sent.strip()))
        # the main index keeps one lead per article, so also look across the index for passages that mention both
        if len(contrasts) < 2:
            try:
                names = [(titles[0], u.subject), (titles[1], u.patient)]
                def mentions(txt, t, nm):
                    if t.lower() in txt.lower():
                        return True
                    if 2 <= len(nm) <= 5 and nm.isalpha():
                        return re.search(r"\b" + re.escape(nm.upper()) + r"s?\b", txt) is not None    # RAM, ROM as written
                    return re.search(r"\b" + re.escape(nm) + r"s?\b", txt, re.I) is not None
                for pp in self.retrieve(f"{titles[0]} {titles[1]} {u.subject} {u.patient} difference unlike", 16):
                    txt = pp.get("text", "")
                    if all(mentions(txt, t, nm) for t, nm in names):
                        for sent in fsents(txt):
                            if any(mentions(sent, t, nm) for t, nm in names) and self.CONTRAST.search(sent) and len(sent.split()) >= 8:
                                contrasts.append((0, clean_title(str(pp.get("title", ""))), sent.strip()))
            except Exception:
                pass
        contrasts.sort(key=lambda x: x[0])
        seen, picked = set(), []
        for _, t, sent in contrasts:
            k = sent[:80]
            if k in seen:
                continue
            seen.add(k); picked.append(f"  • [{t}] {sent}")
            if len(picked) >= 4:
                break
        out = lines + ([common] if common else [])
        if picked:
            out.append("Where they differ:"); out += picked
        else:
            out.append("Neither article sets the two against each other directly; the definitions above are the contrast.")
        why = f"compare — {titles[0]} ({sides[0][2]}); {titles[1]} ({sides[1][2]}); {len(picked)} contrast sentences"
        ans = Answer("\n".join(out), "compare", "compare", f"{titles[0]} vs {titles[1]}", why)
        try:
            ans.path = {"spine": [titles[0], titles[1]], "branches": [[titles[0], heads[0]], [titles[1], heads[1]]] if heads[0] and heads[1] else []}
            ans.actions = self.actions(titles[0])
        except Exception:
            pass
        return ans

    def actions(self, title: str):
        """Ways to go deeper from an answer, offered only when the data for them exists: chart the subject's dated
        numbers (metrics found), inspect it as an asset / drug / food (frame slots that would fill), synthesize."""
        out = []
        if not title:
            return out
        try:
            from . import series as _series
            from ..retrieval import clean_title as _ct
            rows = _series.collect(self, [_ct(title)], max_passages=120)
            metrics = []
            for r in rows:
                if r["metric"] not in metrics:
                    metrics.append(r["metric"])
            if rows:
                out.append({"kind": "chart", "subject": _ct(title), "metrics": metrics[:8], "n": len(rows),
                            "label": f"chart {len(rows)} dated numbers: " + ", ".join(metrics[:5]) + (" …" if len(metrics) > 5 else "")})
                out.append({"kind": "profile", "subject": _ct(title), "label": "indicator sheet (overview, latest values, trends, sources)"})
                low = " ".join(metrics).lower()
                if re.search(r"revenue|net income|debt|cash|assets|margin|employees|shares", low):
                    out.append({"kind": "inspect", "frame": "asset", "subject": _ct(title), "label": "inspect as an asset (business, financial conditions, dependencies, trends)"})
                if re.search(r"dose|half-life|mg|patients|incidence", low):
                    out.append({"kind": "inspect", "frame": "drug", "subject": _ct(title), "label": "inspect as a drug (class, indications, mechanism, adverse effects, doses)"})
                if re.search(r"protein|fat|carbohydrate|potassium|magnesium|calcium|sodium|fiber|calories|vitamin", low):
                    out.append({"kind": "inspect", "frame": "food", "subject": _ct(title), "label": "inspect as a food (composition, roles, intakes)"})
        except Exception:
            pass
        out.append({"kind": "synth", "subject": title, "label": "synthesize across all articles about it"})
        out.append({"kind": "summarize", "subject": title, "label": "summarize (traceable extract of the most important sentences)"})
        return out

    # ------------------------------------------------------------------ instances of a class
    def _synonyms(self, word):
        out = {word}
        if self.wn is not None:
            try:
                for off in self.wn.synsets(word, "n")[:3]:
                    for l in self.wn.lemmas("n", off):
                        out.add(str(l).replace("_", " ").lower())
            except Exception:
                pass
        # job seekers ≈ employment ≈ work; a few domain joins WordNet lacks
        joins = {"jobseekers": {"job", "jobs", "employment", "recruitment", "careers", "hiring"}, "jobseeker": {"job", "employment"}, "job seekers": {"job", "employment", "recruitment"},
                 "employment": {"job", "jobs", "recruitment", "careers"}, "jobs": {"job", "employment", "recruitment"}}
        out |= joins.get(word, set())
        return out

    def instances(self, cls, purpose="", k=300, limit=5):
        """Articles whose lead says 'X is a <class> … (for) <purpose>': the reverse of is_a. Class and purpose words are
        expanded with WordNet synonyms; results ranked by prominence."""
        from .facts import SENT, first_sentence
        from ..retrieval import analyze
        cls_words = [w for w in re.findall(r"[a-z]+", cls.lower()) if w not in ("the", "a", "an", "some", "of", "for", "to", "and", "or", "most", "popular", "main", "best")]
        cls_words = [w[:-1] if w.endswith("s") and len(w) > 4 else w for w in cls_words]
        purpose_words = [w for w in re.findall(r"[a-z]+", purpose.lower()) if len(w) > 2 and w not in ("the", "and", "for", "with")]
        syn = set()
        for w in cls_words + purpose_words:
            syn |= self._synonyms(w)
        self._last_syn = sorted(syn)
        q = " ".join(cls_words + purpose_words + [x for x in syn if " " not in x][:8])
        prom = getattr(self.bm25, "prominence", lambda t: 0)
        seen, hits = set(), []
        for sc, j in self.bm25.search(q, k=k):
            p = self.index.passage(j)
            t = str(p["title"])
            if t in seen:
                continue
            seen.add(t)
            first = first_sentence(p["text"], 260)
            fl = first.lower()
            m = re.search(r"\b(?:is|was|are) (?:an? |the )?([^.;]{0,120})", fl)
            if not m:
                continue
            head = m.group(1)
            if not all(any(sw in head for sw in (self._synonyms(w) | {w})) for w in cls_words):
                continue
            if purpose_words and not any(any(sw in fl for sw in (self._synonyms(w) | {w})) for w in purpose_words):
                continue
            hits.append((t, first, prom(t)))
        hits.sort(key=lambda x: -x[2])
        return hits[:limit]

    # ------------------------------------------------------------------ senses and key facts
    def senses(self, name, chosen, max_senses=3, floor=0.25):
        """Distinct articles that answer to `name` (exact key or disambiguated), by prominence; returned only when at
        least two are within `floor` of the most prominent, i.e. the name is genuinely ambiguous."""
        from ..retrieval import clean_title
        if not hasattr(self.bm25, "title_matches"):
            return []
        prom = getattr(self.bm25, "prominence", None)
        if prom is None:
            return []
        from .facts import first_sentence
        key = name.lower().strip()
        seen, out = set(), []
        cands = list(self.bm25.title_matches(name)[:200])
        if hasattr(self.bm25, "title_coverage"):
            from ..retrieval import analyze
            terms = [t for t in analyze(key) if len(t) > 1]
            if terms:
                cov = self.bm25.title_coverage(terms)
                more = [i for i, c in cov.items() if c >= 0.4 and str(self.index.titles[i]).lower().startswith(key + " ")]
                more.sort(key=lambda i: (len(str(self.index.titles[i])), i))
                cands += more[:80]
        for j in cands:
            t = str(self.index.titles[j])
            if t in seen:
                continue
            seen.add(t)
            tl = t.lower()
            # a sense is the thing itself: "Amazon", "Amazon (company)", "Amazon River", "Amazon, Texas" — not "Amazons", ".amazon", "Amazons!"
            if not (tl == key or tl.startswith(key + " (") or tl.startswith(key + ", ") or tl.startswith(key + " ")):
                continue
            first = first_sentence(self.index.passage(j)["text"], 220)
            if re.search(r"\b(?:may refer to|may also refer to|is a surname|is a given name|disambiguation)\b", first, re.I):
                continue
            out.append((t, first, prom(t)))
            if len(seen) >= 120:
                break
        if not out:
            return []
        # prominence of a bare title counts every passage with the word; measure each sense by its own full title
        # (disambiguator included) so "Amazon (company)" and "Amazon River" are compared on amazon∩company / amazon∩river
        out.sort(key=lambda x: (-x[2], len(x[0])))
        top = out[0][2] or 1
        kept = [x for x in out if x[2] >= floor * top][:max_senses]
        return kept if len(kept) >= 2 else []

    def concept_path(self, title, hops=3, branches=6):
        """The analysis path behind an answer: the spine climbs 'is a' classes article by article (New York → city →
        settlement → …) and the branches are the concepts the article's own lead points to that have articles of their
        own (New York → Hudson River, → Dutch Republic …). Every node is an article title; nothing is invented."""
        from .facts import extract, merge, first_sentence
        spine, seen, out_br = [title], {title.lower()}, []
        cur = title
        for _ in range(hops):
            hit = self.by_title(cur) if cur != title else None
            text = ""
            if cur == title:
                p = self.by_title(title); text = p["text"] if p else ""
            elif hit:
                text = hit["text"]
            if not text:
                break
            cls = None
            fs = first_sentence(text)
            base = cur.lower().split(" (")[0]
            # "<Subject> is a|an|the <noun phrase>" on the first sentence, any noun phrase (facts.py's is_a has a
            # closed class list; the spine needs the open one: settlement, community, substance, study …)
            m = re.search(r"^(?:the\s+|a\s+|an\s+)?" + re.escape(base) + r"\b[^.]{0,160}?\b(?:is|was|are|were)\s+(?:a|an|the|one of the|the largest|the most populous)?\s*((?:[a-z][a-z\-]*\s){0,4}[a-z][a-z\-]*)", fs.lower())
            if m:
                cls = m.group(1).strip()
                cls = re.sub(r"\s+(?:in|of|on|at|for|with|that|which|who|and|or|from|by|to)\b.*$", "", cls)
            if not cls or len(cls) < 3 or cls in PATH_STOP:
                break
            words = cls.split()
            nxt = None
            for k in range(len(words)):                       # longest suffix that is an article: "large human settlement" → "human settlement"
                cand = " ".join(words[k:])
                if len(cand) < 3 or cand in PATH_STOP:
                    continue
                if self._title.get(cand) is not None and cand != base:
                    nxt = str(self.index.titles[self._title[cand]]); break
                if self._title.get(cand.rstrip("s")) is not None and cand.rstrip("s") != base:
                    nxt = str(self.index.titles[self._title[cand.rstrip("s")]]); break
            if not nxt or nxt.lower() in seen:
                if cls.lower() not in seen:
                    spine.append(cls); seen.add(cls.lower())
                break
            spine.append(nxt); seen.add(nxt.lower()); cur = nxt
        # branches: objects named in the article's lead that are articles themselves
        try:
            p = self.by_title(title)
            if p:
                cands = []
                for g in merge(extract(p["text"], title, title)):
                    if g.relation in ("is_a",):
                        continue
                    obj = (g.obj or "").strip()
                    if 2 < len(obj) < 40:
                        cands.append(obj)
                kinds = {}
                for m in re.finditer(r"\b([A-Z][a-z]+(?: [A-Z][a-z]+){0,3})\b", p["text"]):
                    cands.append(m.group(1)); kinds[m.group(1).lower()] = "entity"
                toks = re.findall(r"[a-z][a-z\-]+", p["text"].lower())
                stop = set("the a an of in on at to for and or is are was were be been by with from as that this it its into than then which who where when also most more very large small new old first".split())
                for i in range(len(toks)):
                    for n in (2, 1):
                        ph = " ".join(toks[i:i + n])
                        if n == 1 and (toks[i] in stop or len(toks[i]) < 5):
                            continue
                        if n == 2 and (toks[i] in stop or toks[i + 1:i + 2] and toks[i + 1] in stop):
                            continue
                        if self._title.get(ph) is not None:
                            if n == 1 and self.wn is not None:
                                try:                                  # single common words: nouns only ("major", "world" are not concepts here)
                                    if not self.wn.synsets(ph, "n") or self.wn.synsets(ph, "a") or self.wn.synsets(ph, "s"):
                                        break
                                except Exception:
                                    pass
                            cands.append(ph); kinds.setdefault(ph, "concept"); break
                prom = getattr(self.bm25, "prominence", lambda t: 0)
                bad = getattr(getattr(self, "memory", None), "bad_edges", lambda: set())()
                ranked, hidden_cands = [], []
                for c in cands:
                    cl = c.lower().strip()
                    if cl in seen or cl == title.lower() or cl in PATH_STOP or len(cl) < 4:
                        continue
                    if cl in bad_for(bad, title):
                        hidden_cands.append(cl); continue
                    key = cl if self._title.get(cl) is not None else (cl.rstrip("s") if self._title.get(cl.rstrip("s")) is not None else None)
                    if key is None:
                        continue
                    t2 = str(self.index.titles[self._title[key]])
                    if t2.lower() != key and t2.lower().replace("-", " ") != key:
                        continue                                  # 'coins' → 'COinS': the title must be the word itself
                    if re.search(r"\(disambiguation\)|^list of ", t2.lower()):
                        continue
                    if kinds.get(cl) == "concept" and (re.search(r"\b(?:of|in)\b", title.lower()) or cl in title.lower()):
                        continue                                  # 'Economy of Economy of New York' / 'Nation of …': no concept links off a topic article
                    seen.add(cl)
                    ranked.append((prom(t2), t2, kinds.get(cl, "entity")))
                ranked.sort(key=lambda x: -x[0])
                out_br = [[title, t2, kind] for _, t2, kind in ranked[:branches] if _ > 0 or len(ranked) <= branches]
                # links you marked × stay visible, struck through, so a penalty is a judgement you can see and undo
                for cl in dict.fromkeys(hidden_cands):
                    key = cl if self._title.get(cl) is not None else cl.rstrip("s")
                    if self._title.get(key) is not None:
                        out_br.append([title, str(self.index.titles[self._title[key]]), "hidden"])
        except Exception:
            pass
        return {"spine": spine, "branches": out_br}

    @staticmethod
    def render_path(path):
        if not path or not path.get("spine"):
            return ""
        s = " → ".join(path["spine"])
        if path.get("branches"):
            s += " | " + ", ".join(f"{br[0]} → {br[1]}" for br in path["branches"])
        return s

    def key_facts(self, title, max_items=6):
        """Three or four facts from the article's own passages (all shards): what it is, class, founded/role, numbers."""
        try:
            from .synth import Synthesizer
            from .facts import extract, merge, verb_class, LABEL
            syn = Synthesizer(self.index, self.system, k_articles=1, per_article_words=160, title_map=self._title)
            pas = [p for p in syn.passages(title, title) if str(p.get("title", "")) == title][:12]
            facts = []
            for p in pas:
                facts += extract(p["text"], title, title)
            base = title.lower().split(" (")[0]
            allg = merge(facts)
            groups = [g for g in allg if g.facts and g.facts[0].subject.lower().strip() in (title.lower(), base)]
            others = [g for g in allg if g.relation in ("founded", "role") and g.facts and g.facts[0].subject.lower().strip() not in (title.lower(), base)
                      and base in g.obj.lower()]
            order = {"is_a": 0, "class": 1, "role": 2, "founded": 3, "alias": 4, "treats": 5, "affects": 6, "number": 7, "causes": 8}
            groups.sort(key=lambda g: (order.get(g.relation, 9), -g.support))
            parts, seen = [], set()
            for g in others[:2]:
                f = g.facts[0]
                yr = re.search(r"\b(?:19|20)\d{2}\b", f.sentence)
                txt = f"{f.value if g.relation == 'founded' else 'led'} by {f.subject}" + (f" ({yr.group(0)})" if yr else "")
                seen.add(txt); parts.append(txt)
            # verb records from the lead: "developed theory of relativity", "received Nobel Prize"
            try:
                for p in pas[:2]:
                    recs, _ = syn.records(p)
                    for a, v, o, st, sent in recs:
                        if base in str(a).lower() or str(a).lower() in base or (len(base.split()) > 1 and str(a).lower() == base.split()[-1]):
                            if v.lower() in ("be", "have", "report", "employ", "include", "use", "make", "say", "call", "see", "take", "give", "get") or st == "negated":
                                continue
                            from .reader import past
                            txt = f"{past(v)} {o}"
                            if txt not in seen:
                                seen.add(txt); parts.append(txt)
                        if len(parts) >= 3:
                            break
            except Exception:
                pass
            for g in groups:
                if g.relation == "number":
                    vals = g.values
                    if not vals:
                        continue
                    txt = f"{g.obj} {vals[0][0]}"
                elif g.relation.endswith("affects"):
                    txt = f"{verb_class(g.facts[0].value)} {g.obj}"
                elif g.relation == "founded":
                    txt = f"{g.facts[0].value} {g.written}"
                else:
                    txt = f"{LABEL.get(g.relation, g.relation)} {g.written if g.relation in ('is_a', 'class', 'alias', 'role') else g.obj}"
                if txt in seen:
                    continue
                seen.add(txt); parts.append(txt)
                if len(parts) >= max_items:
                    break
            return "; ".join(parts)
        except Exception:
            return ""

    @staticmethod
    def _plain(u, p, ev, verdict):
        from .facts import SENT as _SENT
        sents = _SENT.split(p["text"].strip())
        first = sents[0]
        attr = (u.extra or {}).get("attribute")
        if attr == "events":
            return p["text"].strip()                                  # the year/place events answer is already assembled
        if attr:
            # the sentence that states the attribute (with a number, or a length unit for distances), not the lead
            from .questions import NUMBER, _has
            pat = re.compile(r"\d[\d,.]*\s*(?:km|kilomet|mi\b|miles?)", re.I) if u.type == "distance" else (re.compile(".") if u.type == "aspect" else NUMBER)
            cues = (attr,) if attr != "used" else ("used", "treat", "treatment", "indicated", "prescribed")
            for x in sents:
                if (u.type == "distance" or any(_has(re.findall(r"[a-z0-9]+", x.lower()), c) for c in cues)) and pat.search(x):
                    return x if x == first else f"{x} — {p.get('title', '')}"
        if u.type == "yesno" and verdict:
            return {"supported": "Yes — ", "negated": "No — ", "reversed": "The other way round — "}[verdict] + first
        if ev and u.type in ("agent", "patient"):
            a, v, pt, st = ev[0]
            return f"{a} {v} {pt}" + (" (negated)" if st == "negated" else "") + f". — {first}"
        return first
