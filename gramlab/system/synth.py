"""Synthesis: an answer built from many articles, not one passage.

    passages (distinct articles) → board records per passage → canonical triples (subject, action, object)
    → clusters with *support* (how many articles state it) → rules (disputed negations, differing numbers)
    → ranked statements rendered as plain sentences with their sources.

A statement's weight:  support  ×  aboutness of its participants in the question  ×  verb informativeness,
doubled when it comes from the lead passage of the article titled like the question's subject. "be/have" records
("X is a physicist") are kept but weighted low: they describe, they rarely inform.

Everything here is deterministic and traceable: every sentence in the output points at the articles it came from.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field

from .questions import understand, NUMBER

WEAK_VERBS = {"be", "have", "do", "make", "get", "take", "give", "go", "come", "use", "say", "see", "know", "include", "become"}
_DET = re.compile(r"^(?:the|a|an|his|her|their|its|this|that|these|those)\s+", re.I)


def canon(label: str) -> str:
    """Canonical form of an entity label: lowercase, no determiner, no trailing possessive, single spaces."""
    s = _DET.sub("", str(label).strip())
    s = re.sub(r"'s$", "", s)
    return re.sub(r"\s+", " ", s).lower()


def _alias_of(label_c: str, subject_c: str) -> bool:
    """Does this label name the question's subject? Full match, or the subject's last word as a bare surname
    ("einstein" for "albert einstein"), or the subject fully inside the label ("marie curie" in "marie skłodowska curie")."""
    if not subject_c:
        return False
    if label_c == subject_c:
        return True
    sw = subject_c.split()
    lw = label_c.split()
    # initials: "john f. kennedy" names "john fitzgerald kennedy"; "j. r. r. tolkien" names "john ronald reuel tolkien"
    if len(sw) > 1 and len(lw) > 1 and lw[0] == sw[0] and lw[-1] == sw[-1] and any(len(x.rstrip(".")) == 1 for x in sw[1:-1] + lw[1:-1]):
        mids_s, mids_l = sw[1:-1], lw[1:-1]
        if len(mids_s) == len(mids_l) and all(a.rstrip(".") == b.rstrip(".") or a[0] == b[0] and (len(a.rstrip(".")) == 1 or len(b.rstrip(".")) == 1) for a, b in zip(mids_s, mids_l)):
            return True
        if not mids_s or not mids_l:
            return True
    if len(sw) > 1 and label_c == sw[-1]:
        return True
    if label_c.rstrip("s") == subject_c.rstrip("s"):
        return True
    # a one-word subject inside a longer label is a different thing ("magnesium transporter", "magnesium oxide");
    # a multi-word name inside a longer label is the same person/thing with more names ("marie curie" in "marie skłodowska curie")
    # … but only with the extra names in the middle: "marie skłodowska curie" yes, "hong kong dollar" / "hong kong watch" no
    lw = label_c.split()
    return len(sw) > 1 and len(lw) > len(sw) and lw[0] == sw[0] and lw[-1] == sw[-1] and f" {subject_c} " in f" {label_c} " and not any(x in lw[1:-1] for x in sw[1:-1] or []) if len(sw) > 2 else (len(sw) == 2 and len(lw) > 2 and lw[0] == sw[0] and lw[-1] == sw[-1])


def _conjuncts(label: str):
    """'polonium and radium' -> ['polonium', 'radium']; 'Marie and Pierre Curie' -> ['Marie Curie', 'Pierre Curie']
    (a shared surname is distributed to a bare first name). None when the label is not a short coordination."""
    if not re.search(r"\s+and\s+", label or ""):
        return None
    parts = [x.strip() for x in re.split(r"\s+and\s+|\s*,\s*", label) if x.strip()]
    if not (1 < len(parts) <= 4 and all(len(x.split()) <= 3 for x in parts)):
        return None
    last = parts[-1].split()
    if len(last) >= 2 and last[0][:1].isupper() and all(len(x.split()) == 1 and x[:1].isupper() for x in parts[:-1]):
        parts = [f"{x} {' '.join(last[1:])}" for x in parts[:-1]] + [parts[-1]]
    return parts


@dataclass
class Statement:
    subject: str
    action: str
    obj: str
    status: str                         # asserted | negated
    sources: list = field(default_factory=list)     # (title, sentence) pairs
    weight: float = 0.0
    disputed: bool = False
    shown: dict = field(default_factory=dict)       # canonical -> label as written (most frequent)

    @property
    def support(self):
        return len({t for t, _ in self.sources})


class Synthesizer:
    def __init__(self, index, system, k_articles=16, per_article_words=120, about_model=None, title_map=None):
        self.index, self.system = index, system
        self.k, self.words = k_articles, per_article_words
        self.title_map = title_map                            # lowercase title -> first passage index (chat._title)

    # ------------------------------------------------------------------ gathering
    def passages(self, question, subject=None):
        """Top passages from distinct articles; the article titled like the subject (if any) first."""
        from ..retrieval import cut_words
        seen, out, per_title = set(), [], {}
        q = question if not subject else f"{subject} {question}"
        subj_l = (subject or "").lower().strip()
        used = set()
        # every indexed passage of the subject's own article first (full-text shards hold many per article)
        if subj_l:
            titles = getattr(self.index, "titles", None)
            starts = []
            if self.title_map is not None and subj_l in self.title_map:
                starts.append(self.title_map[subj_l])
            # other shards: their own runs of the title (title_matches lists every passage index with that title key)
            tm = getattr(getattr(self.index, "bm25", self.index), "title_matches", None)
            if tm is not None and titles is not None:
                from ..retrieval import section_base as _sb
                same = lambda i: _sb(str(titles[i])).lower() == subj_l        # 'Metformin — Warnings' counts as Metformin; 'Hong Kong (TV series)' does not
                for i in tm(subject):
                    if same(i) and (i == 0 or not same(i - 1)) and i not in starts:
                        starts.append(i)
            if titles is not None:
                n = len(titles)
                for i in sorted(starts):
                    j = i
                    while j < n and same(j) and j - i < 60:
                        if j not in used:
                            p = self.index.passage(j); p["text"] = cut_words(p["text"], self.words); p["index"] = j
                            out.append(p); used.add(j)
                        j += 1
                    per_title[str(titles[i])] = per_title.get(str(titles[i]), 0) + (j - i)
        for p in self.index.retrieve(q, k=self.k * 6, max_words=self.words):
            t = str(p.get("title", ""))
            if p.get("index") in used or per_title.get(t, 0) >= 3:
                continue
            if subj_l and self._namesake(t, p["text"], subj_l):
                continue
            if subj_l and not self._relevant(p["text"], subj_l):
                continue
            out.append(p); used.add(p.get("index")); per_title[t] = per_title.get(t, 0) + 1
            if len(out) >= self.k + 20:
                break
        return out

    WORK = re.compile(r"\b(?:is|was) (?:an? |the )?(?:\d{4} )?(?:[A-Za-z'’-]+ ){0,5}?(?:film|movie|album|song|single|novel|book|series|band|game|episode|play|opera|musical|painting|sculpture|company|magazine|newspaper|label|special|short|track|ep|compilation|soundtrack|anthology|sitcom|miniseries|poem|carol|hymn|video)\b", re.I)

    @staticmethod
    def _namesake(title, text, subj_l):
        """A title that is the subject plus a bracketed disambiguator, or a lead that calls the thing a work/company
        while the subject's own word order says otherwise: 'Einstein (song)', 'Side Effects (2013 film)'."""
        tl = title.lower()
        if "(" in title and tl.split("(")[0].strip() == subj_l:
            return True
        if tl != subj_l and subj_l in tl and re.search(r"\((?:[^)]*\b)?(?:film|movie|album|song|single|ep|band|video game|game|series|novel|book|episode|musical|tv series|miniseries|soundtrack)\)", tl):
            return True                                     # "Christmas with You (Rick Springfield album)"
        parts = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=2)
        first = parts[0]
        if len(first) < 40 and len(parts) > 1:
            first = first + " " + parts[1]                  # "Your Christmas or Mine? is a 2022 …": the title's own '?' is not a sentence end
        first = first[:220]
        if tl != subj_l and subj_l in tl and Synthesizer.WORK.search(first):
            return True
        return False

    @staticmethod
    def _relevant(text, subj_l, window=600):
        """The subject appears early (in the lead part of the passage) — a cheap stand-in for 'is a main entity' until
        the passage-level aboutness score is exposed."""
        words = [w for w in subj_l.split() if len(w) > 2]
        head = text[:window].lower()
        return all(w in head for w in words) if words else True

    def records(self, passage, components=None):
        doc = self.system.run(passage["text"], f"synth:{passage.get('title', '')}", upto="entities", only=components)
        an = doc.layers.get("analysis")
        if an is None:
            return [], {}
        lab = an.reg.label
        sents = [" ".join(s.forms) for s in an.sents]
        recs = [(lab[a], v, lab[p], st, sents[si] if si < len(sents) else "") for a, v, p, st, si in an.records]
        about = {}
        try:
            for label, kind, sc in an.about("graph", k=8):
                about[canon(label)] = sc
        except Exception:
            pass
        return recs, about

    # ------------------------------------------------------------------ synthesis
    def synthesize(self, question, components=None, subject=None):
        u = understand(question)
        subject = (subject or u.subject or "").strip()
        subject_c = canon(subject)
        pas = self.passages(question, subject or None)
        lead_title = str(pas[0]["title"]) if pas and subject and str(pas[0]["title"]).lower() == subject.lower() else None
        article_titles = list(dict.fromkeys(str(p.get("title", "")) for p in pas))
        clusters: dict[tuple, Statement] = {}
        numbers = defaultdict(list)                       # (subject, attribute-ish verb/object) -> [(number text, title)]
        from .facts import extract as extract_facts, merge as merge_facts
        facts = []
        from ..retrieval import clean_title as _ct
        own = {"is_a", "class", "alias", "role", "founded", "number"}
        for p in pas:
            title = str(p.get("title", ""))
            if subject:
                fs = extract_facts(p["text"], title, subject)
                if _ct(title).lower() != subject.lower():
                    # what the subject *is* comes from its own article(s) only; another article that happens to open
                    # "New York City is the first single by …" is a namesake, not a statement about the city
                    fs = [f for f in fs if not (f.relation in own and _alias_of(canon(f.subject), subject_c))]
                facts += fs
            recs, about = self.records(p, components)
            own_article = bool(subject) and _ct(title).lower() == subject.lower()
            split_recs = []
            for a, v, o, st, sent in recs:
                # "she discovered polonium and radium": in the subject's own article a pronoun actor is the subject,
                # and a coordinated object is one record per conjunct
                if own_article and a.lower().strip() in ("she", "he", "it", "they", "her", "his", "its", "their"):
                    a = subject
                actors = _conjuncts(a) or [a]
                objs = _conjuncts(o) or [o]
                split_recs += [(x, v, y, st, sent) for x in actors for y in objs]
            sw_ = subject_c.split()
            for a, v, o, st, sent in split_recs:
                ac, oc = canon(a), canon(o)
                # a bare first name in a sentence that carries the surname is the subject: "discovered by Marie and
                # Pierre Curie" → the linker's actor "Marie" is Marie Curie
                if len(sw_) >= 2 and ac == sw_[0] and sw_[-1] in sent.lower():
                    ac = subject_c
                if _alias_of(ac, subject_c):
                    ac = subject_c
                if _alias_of(oc, subject_c):
                    oc = subject_c
                if subject_c and subject_c not in (ac, oc) and not any(_alias_of(x, subject_c) for x in (ac, oc)):
                    # keep only statements touching the subject when the question has one
                    if not any(w in sent.lower() for w in subject_c.split() if len(w) > 3):
                        continue
                key = (ac, v.lower(), oc)
                stt = clusters.get(key)
                if stt is None:
                    stt = clusters[key] = Statement(ac, v.lower(), oc, st)
                elif stt.status != st:
                    stt.disputed = True
                for c_, raw in ((ac, a), (oc, o)):
                    d = stt.shown.setdefault(c_, {}); d[str(raw)] = d.get(str(raw), 0) + 1
                if (title, sent) not in stt.sources:
                    stt.sources.append((title, sent))
                informativeness = 0.35 if v.lower() in WEAK_VERBS else 1.0
                aboutness = 0.5 + max(about.get(ac, 0.0), about.get(oc, 0.0))
                lead_bonus = 2.0 if title == lead_title else 1.0
                stt.weight += informativeness * aboutness * lead_bonus
                for num in NUMBER.findall(sent):
                    if len(num.replace(",", "").replace(".", "")) >= 3:
                        numbers[(ac if ac == subject_c else oc, v.lower())].append((num, title))
        # "won prize" and "won Nobel Prize" are one statement: fold an object into a longer object that contains its words
        by_sv = defaultdict(list)
        for key, st_ in clusters.items():
            by_sv[(key[0], key[1])].append(key)
        for (sub, verb), keys in by_sv.items():
            keys.sort(key=lambda k: -len(k[2].split()))
            for small in list(keys):
                sw = set(small[2].split())
                for big in keys:
                    if big is small or big not in clusters or small not in clusters:
                        continue
                    if sw < set(big[2].split()):
                        tgt, src_ = clusters[big], clusters.pop(small)
                        tgt.sources += [x for x in src_.sources if x not in tgt.sources]; tgt.weight += src_.weight
                        tgt.disputed = tgt.disputed or src_.disputed or tgt.status != src_.status
                        for c_, d in src_.shown.items():
                            for raw, n in d.items():
                                tgt.shown.setdefault(c_, {})[raw] = tgt.shown.get(c_, {}).get(raw, 0) + n
                        break
        # support multiplies: a statement in three articles outweighs the same statement in one
        for s in clusters.values():
            s.weight *= 1.0 + math.log(max(1, s.support))
        ranked = sorted(clusters.values(), key=lambda s: (-s.support, -s.weight))
        agreed = [s for s in ranked if s.support >= 2]
        single = [s for s in ranked if s.support == 1]
        # numbers that disagree between articles for the same subject/verb
        ranges = []
        for key, vals in numbers.items():
            distinct = {}
            for num, title in vals:
                distinct.setdefault(num, set()).add(title)
            if len(distinct) >= 2 and key[0] == subject_c:
                ranges.append((key, sorted(((n, sorted(t)) for n, t in distinct.items()), key=lambda x: -len(x[1]))[:4]))
        focus = (u.extra or {}).get("attribute", "") or ("mechanism" if u.type == "manner" else "")
        return {"question": question, "type": u.type, "subject": subject, "focus": focus, "articles": article_titles,
                "agreed": agreed, "single": single, "disputed": [s for s in ranked if s.disputed], "ranges": ranges,
                "facts": merge_facts([f for f in facts if f.subject.lower().strip(" ,") in (subject.lower(), subject_c) or _alias_of(canon(f.subject), subject_c)]),
                "about": merge_facts([f for f in facts if not (f.subject.lower().strip(" ,") in (subject.lower(), subject_c) or _alias_of(canon(f.subject), subject_c))
                                      and (subject_c in canon(f.obj) or _alias_of(canon(f.obj), subject_c))])}

    # ------------------------------------------------------------------ rendering
    @staticmethod
    def sentence(s: Statement) -> str:
        from .reader import past
        show = lambda c: max(s.shown.get(c, {c: 1}).items(), key=lambda x: x[1])[0]
        subj = show(s.subject); subj = subj[:1].upper() + subj[1:]
        verb = past(s.action) if s.status != "negated" else "did not " + s.action
        return f"{subj} {verb} {show(s.obj)}."

    def render(self, result, max_agreed=6, max_single=4):
        lines = []
        src = lambda s: "; ".join(sorted({t for t, _ in s.sources})[:3])
        if result.get("facts"):
            from .facts import render as render_facts
            txt = render_facts(result["facts"], result["subject"] or "It", focus=result.get("focus", ""))
            if txt:
                lines.append(txt)
        if result.get("about"):
            from .facts import LABEL
            parts = []
            for g in result["about"][:6]:
                who = g.facts[0].subject
                verb = g.facts[0].value if g.relation == "founded" else LABEL.get(g.relation, g.relation)
                parts.append(f"{who} {verb} {g.written}  [{'; '.join(g.sources[:2])}]")
            if parts:
                lines.append("Said of it by others: " + "; ".join(parts))
        if result["agreed"]:
            lines.append(f"Stated by more than one article:")
            for s in result["agreed"][:max_agreed]:
                lines.append(f"  • {self.sentence(s)}  [{s.support} articles: {src(s)}]" + ("  — disputed: another article negates it" if s.disputed else ""))
        if result["single"]:
            lines.append("Stated once:")
            for s in result["single"][:max_single]:
                lines.append(f"  • {self.sentence(s)}  [{src(s)}]")
        for (subj, verb), vals in result["ranges"][:3]:
            lines.append(f"Different numbers with '{subj} {verb}': " + ", ".join(f"{n} ({', '.join(t[:2])})" for n, t in vals))
        if not lines:
            lines.append("No records about the subject in the retrieved articles.")
        lines.append(f"Read {len(result['articles'])} articles: " + ", ".join(result["articles"][:8]) + ("…" if len(result["articles"]) > 8 else ""))
        return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ pathways
SYSTEMS = {
    "nervous system": ["nerve", "nerves", "neuron", "neurons", "neuronal", "neural", "neuro", "brain", "synapse", "synaptic", "neurotransmitter", "neuromuscular", "cns", "spinal"],
    "cardiovascular system": ["heart", "cardiac", "blood pressure", "artery", "arteries", "vascular", "blood vessel", "arrhythmia", "myocard"],
    "muscles": ["muscle", "muscular", "contraction", "cramp", "skeletal muscle", "smooth muscle"],
    "bones": ["bone", "skeletal", "osteo", "calcium"],
    "immune system": ["immune", "immunity", "inflammation", "inflammatory", "lymphocyte", "antibod"],
    "digestive system": ["gut", "intestin", "bowel", "stomach", "digest", "absorption"],
    "kidneys": ["kidney", "renal", "nephr"],
    "liver": ["liver", "hepatic"],
    "blood sugar": ["glucose", "insulin", "glyc"],
    "interest rates": ["interest rate", "rates", "borrowing cost", "federal funds", "yield", "monetary policy", "central bank"],
    "inflation": ["inflation", "prices", "cpi", "cost of living", "purchasing power"],
    "margins": ["margin", "profitability", "costs", "pricing power"],
    "revenue": ["revenue", "sales", "demand", "orders", "backlog"],
    "supply chain": ["supplier", "supply", "shortage", "manufactur", "foundry", "components", "logistics"],
}


def target_terms(target: str):
    t = target.lower().strip()
    terms = set(w for w in re.findall(r"[a-z]+", t) if len(w) > 3 and w not in ("system", "systems", "body", "human", "function", "health", "level", "levels"))
    for k, v in SYSTEMS.items():
        if k in t or any(w in k for w in terms):
            terms |= set(v)
    return terms


def mentions(text: str, terms) -> bool:
    tl = text.lower()
    return any(x in tl for x in terms)


class Pathfinder:
    """how does X affect Y: 1. what X is and does (facts about X); 2. the things X acts on (intermediates with an
    article of their own); 3. which of those reach Y, by facts about them; 4. direct statements that already link
    X and Y. Every hop is a fact with a source; a path is two facts."""

    def __init__(self, synth: Synthesizer):
        self.s = synth

    def facts_about(self, subject, hint="", k=12):
        from .facts import extract, merge
        pas = self.s.passages(f"{subject} {hint}".strip(), subject)
        facts = []
        for p in pas[: k + 40]:
            facts += extract(p["text"], str(p.get("title", "")), subject)
        subj_c = canon(subject)
        words = [w for w in subj_c.split() if len(w) > 2]
        own = lambda f: f.source.lower() == subject.lower() or all(w in f.sentence.lower() for w in words)
        same = lambda a, b: a == b or a.rstrip("s") == b.rstrip("s")
        # "Magnesium oxide is an inorganic compound" is about the oxide, not magnesium: compounds/derivatives are not the subject
        facts = [f for f in facts if (same(canon(f.subject), subj_c) or _alias_of(canon(f.subject), subj_c)) and own(f)]
        return merge(facts), list(dict.fromkeys(str(p.get("title", "")) for p in pas))

    def has_article(self, name):
        key = name.lower().strip()
        if self.s.title_map is not None:
            if key in self.s.title_map:
                return name
            # singular / capitalised variants
            for v in (key.rstrip("s"), key.title(), key.title().rstrip("s")):
                if v.lower() in self.s.title_map:
                    return v
        return None

    def run(self, subject, target, max_intermediates=8):
        terms = target_terms(target)
        gen, read = self.facts_about(subject)
        direct = [g for g in gen if any(mentions(g.obj, terms) or mentions(f.sentence, terms) for f in g.facts)]
        # intermediates: what X acts on / works by / causes, that have an article of their own
        cands = []
        for g in sorted(gen, key=lambda g: (-g.support, g.relation != "affects")):
            if g.relation in ("affects", "mechanism", "causes", "treats", "class", "is_a"):
                art = self.has_article(g.obj) or self.has_article(re.sub(r"^(?:the )?(?:activity|synthesis|release|production|function|levels?) of (?:the )?", "", g.obj))
                if art and art.lower() != subject.lower():
                    cands.append((art, g))
            if len(cands) >= max_intermediates:
                break
        paths = []
        for art, g1 in cands:
            hop, _ = self.facts_about(art, target, k=6)
            for g2 in hop:
                if mentions(g2.obj, terms) or any(mentions(f.sentence, terms) for f in g2.facts):
                    paths.append((g1, art, g2))
        paths.sort(key=lambda t: -(min(t[0].support, t[2].support) * 10 + t[0].support + t[2].support + (3 if mentions(t[2].obj, terms) else 0)))
        return {"subject": subject, "target": target, "general": gen, "direct": direct, "paths": paths, "read": read, "intermediates": [a for a, _ in cands]}

    @staticmethod
    def _say(g):
        from .facts import verb_class, LABEL
        if g.relation.endswith("affects"):
            return f"{verb_class(g.facts[0].value)} {g.obj}"
        return f"{LABEL.get(g.relation, g.relation)} {g.obj}"

    def render(self, r, max_general=6, max_paths=6):
        from .facts import render as render_facts
        lines = [f"{r['subject']} — general:"]
        lines.append("  " + render_facts(r["general"][:40], r["subject"], max_items=5).replace("\n", "\n  "))
        if r["direct"]:
            lines.append(f"Statements about {r['subject']} that mention {r['target']}:")
            for g in r["direct"][:max_general]:
                lines.append(f"  • {r['subject']} {self._say(g)}  [{g.support}: {'; '.join(g.sources[:2])}]")
        if r["paths"]:
            lines.append(f"Paths from {r['subject']} to {r['target']} through one intermediate:")
            seen = set()
            for g1, art, g2 in r["paths"]:
                key = (art, g2.obj)
                if key in seen:
                    continue
                seen.add(key)
                lines.append(f"  • {r['subject']} {self._say(g1)} [{'; '.join(g1.sources[:2])}]  →  {art} {self._say(g2)} [{'; '.join(g2.sources[:2])}]")
                if len(seen) >= max_paths:
                    break
        elif r["intermediates"]:
            lines.append(f"No indexed statement links {', '.join(r['intermediates'][:5])} to {r['target']}.")
        lines.append(f"Read: {', '.join(r['read'][:8])}; intermediates tried: {', '.join(r['intermediates'][:8]) or 'none'}")
        return "\n".join(lines)
