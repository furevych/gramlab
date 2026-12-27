"""BM25 passage retrieval over the Wikipedia dumps, so a small model can answer from a retrieved
passage instead of from (non-existent) memorised facts.

  python -m gramlab.retrieval build  --wiki data/simplewiki.jsonl --wiki data/enwiki.jsonl --out work/bm25
  python -m gramlab.retrieval search --index work/bm25 --q "Tell me about Belgrade." -k 3
  python -m gramlab.retrieval eval   --index work/bm25 --wiki data/simplewiki.jsonl --n 2000 --out results/retrieval_bm25.json

`eval` is the retrieval scoreboard: recall@k over two kinds of query with a known gold article —
"title" queries ("Tell me about <title>.") and "body" queries (a sentence from the article *below* the indexed
lead paragraph, so the words differ from the passage). It saves the query set (work/bm25/eval_queries.jsonl) so a
dense teacher baseline (scripts/teacher_embed.py) and later the grammar meaning map are scored on identical queries.

Index = one passage per article (its lead paragraph, cut to --max_words words at a sentence boundary),
scored with BM25 (k1=1.5, b=0.75) and the title counted twice. Stored as a scipy CSC matrix of
precomputed BM25 term weights (passages x terms), so a query is a sum of a few columns: ~1 ms for
300k passages. Pure numpy/scipy, nothing to install.

The retrieval-conditioned chat format (shared by scripts/make_rag_qa.py, finetune.py and chat.py):
    Context: <title>: <passage>
    Question: <user question>
"""
import argparse, array, json, math, os, random, re, sys, threading, time, unicodedata
import numpy as np
import scipy.sparse as sp

STOPWORDS = set("""a an the of in on at to for from by with and or as is are was were be been being am this that these
those it its into than then there their they them he she his her him we our us you your i me my mine not no nor but if
about over under after before while during which who whom whose what when where why how also can could may might will
would shall should do does did done has have had having such more most very so too just only any some all each both
either neither own same other another much many s t re ve ll d tell know describe explain say give please something
anything want like mean need find show help""".split())
_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("sses"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def analyze(text: str):
    """lowercase, strip accents, split on non-alphanumerics, drop stopwords, crude plural stemming."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    return [_stem(w) for w in _TOKEN.findall(text) if w not in STOPWORDS]


def cut_words(text: str, max_words: int) -> str:
    """First max_words words, preferring to stop at the last sentence end inside the limit."""
    words = text.split()
    if len(words) <= max_words:
        return " ".join(words)
    head = words[:max_words]
    for j in range(len(head) - 1, max(len(head) // 2, 0), -1):
        if head[j].endswith((".", "!", "?")) and not head[j].endswith(".."):
            return " ".join(head[:j + 1])
    return " ".join(head) + " ..."


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def split_passages(text, max_words=100, min_words=20):
    """Consecutive sentence-aligned windows of about max_words over the whole text — nothing is dropped. A paragraph
    longer than the budget becomes several passages; short paragraphs are merged with the next until min_words."""
    buf, n = [], 0
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        for sent in _SENT_SPLIT.split(para):
            w = len(sent.split())
            if n and n + w > max_words:
                yield " ".join(buf); buf, n = [], 0
            buf.append(sent); n += w
            if w > max_words:                                   # one very long sentence: hard cut
                yield cut_words(" ".join(buf), max_words); buf, n = [], 0
    if buf and (n >= min_words or True):
        yield " ".join(buf)


def iter_wiki_passages(path, max_words=100, per_doc=1, min_words=20):
    """{"title","text"} per line (scripts/fetch_wikipedia.py output) -> (title, passage) pairs. per_doc=1 keeps the lead
    paragraph cut to max_words (the general index); per_doc>1 walks the whole text in sentence-aligned windows."""
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if per_doc <= 1:
                for para in r["text"].split("\n"):
                    para = para.strip()
                    if len(para.split()) < min_words:
                        continue
                    yield r["title"], cut_words(para, max_words)
                    break
                continue
            n = 0
            for passage in split_passages(r["text"], max_words, min_words):
                if len(passage.split()) < min(min_words, 10):
                    continue
                yield r["title"], passage
                n += 1
                if n >= per_doc:
                    break


def section_base(title: str) -> str:
    """'Metformin — Warnings' -> 'Metformin'; parentheses are kept ('Hong Kong (TV series)' stays a different article)."""
    return re.sub(r"\s+[—–]\s+.*$", "", title).strip()


def clean_title(title: str) -> str:
    """'Gravity (software)' -> 'Gravity'; module records 'Metformin — Adverse effects' -> 'Metformin' (the part before
    the em dash is the subject, the rest a section name)."""
    t = re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()
    return re.sub(r"\s+[—–]\s+.*$", "", t).strip()


EVAL_TEMPLATES = ["Tell me about {t}.", "What is {t}?", "What do you know about {t}?", "{t}"]


def make_eval_queries(wiki_paths, n=2000, seed=7, min_words=20):
    """n queries with a known gold article: half "title", half "body" (a sentence from a later paragraph)."""
    rng = random.Random(seed)
    cands = []
    for path in wiki_paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                paras = [p.strip() for p in r["text"].split("\n") if len(p.split()) >= min_words]
                if len(paras) >= 2 and "may refer to" not in paras[0][:200]:
                    cands.append((r["title"], paras[1]))
    rng.shuffle(cands)
    out = []
    for title, para in cands:
        if len(out) >= n:
            break
        t = clean_title(title)
        if not t:
            continue
        if len(out) % 2 == 0:
            out.append({"kind": "title", "query": rng.choice(EVAL_TEMPLATES).format(t=t), "gold": t})
        else:
            sents = [x for x in re.split(r"(?<=[.!?])\s+", para) if 8 <= len(x.split()) <= 30]
            if not sents:
                continue
            out.append({"kind": "body", "query": sents[0], "gold": t})
    return out


def recall_at_k(search_titles, queries, ks=(1, 5, 10)):
    """search_titles(query, k) -> list of titles. Returns recall@k overall and per query kind."""
    kmax = max(ks)
    hits = {kind: {k: 0 for k in ks} for kind in ("title", "body", "all")}
    counts = {"title": 0, "body": 0, "all": 0}
    for q in queries:
        titles = [clean_title(t).lower() for t in search_titles(q["query"], kmax)]
        gold = q["gold"].lower()
        rank = titles.index(gold) + 1 if gold in titles else None
        for kind in (q["kind"], "all"):
            counts[kind] += 1
            for k in ks:
                hits[kind][k] += int(rank is not None and rank <= k)
    return {kind: {f"recall@{k}": round(hits[kind][k] / max(counts[kind], 1), 4) for k in ks} | {"n": counts[kind]}
            for kind in hits}


def format_rag_user(passages, question: str) -> str:
    """passages: list of {"title","text"}. The user turn the fine-tuned model is trained on."""
    lines = [f"Context: {p['title']}: {p['text']}" for p in passages]
    return "\n".join(lines + [f"Question: {question}"])


def passages_file(folder, meta=None):
    """Path of the article texts that belong to the index in this folder."""
    if meta is None:
        try:
            with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
                meta = json.load(f)
        except (OSError, ValueError):
            meta = {}
    return os.path.join(folder, os.path.basename(str(meta.get("passages_file") or "passages.jsonl")))


class BM25Index:
    def __init__(self, W, vocab, titles, offsets, passages_path, meta):
        self.W, self.vocab, self.titles, self.offsets, self.meta = W, vocab, titles, offsets, meta
        self.passages_path = passages_path
        self._fh = None

    def __len__(self):
        return len(self.titles)

    # ---------------------------------------------------------------- build / save / load
    @classmethod
    def build(cls, pairs, out_dir, k1=1.5, b=0.75, title_weight=2, log_every=50000):
        os.makedirs(out_dir, exist_ok=True)
        vocab, titles, offsets = {}, [], array.array("q")
        rows, cols, tfs = array.array("i"), array.array("i"), array.array("f")
        dl = array.array("i")
        t0 = time.time()
        # A running chat may still read the old texts by position: a rebuild never overwrites them, it writes a new file.
        before = passages_file(out_dir); name = "passages.jsonl" if not os.path.exists(before) else f"passages-{int(time.time() * 1000)}.jsonl"
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as fp:
            for i, (title, text) in enumerate(pairs):
                offsets.append(fp.tell())
                fp.write(json.dumps({"title": title, "text": text}, ensure_ascii=False) + "\n")
                titles.append(title)
                toks = analyze(title) * title_weight + analyze(text)
                dl.append(len(toks))
                counts = {}
                for t in toks:
                    counts[t] = counts.get(t, 0) + 1
                for t, c in counts.items():
                    tid = vocab.get(t)
                    if tid is None:
                        tid = vocab[t] = len(vocab)
                    rows.append(i); cols.append(tid); tfs.append(c)
                if log_every and (i + 1) % log_every == 0:
                    print(f"[bm25] {i+1:,} passages, {len(vocab):,} terms, {len(rows):,} postings, {time.time()-t0:.0f}s", flush=True)
        N, V = len(titles), len(vocab)
        rows, cols, tfs, dl = (np.frombuffer(a, dtype=np.int32) if a.typecode == "i" else np.frombuffer(a, dtype=np.float32)
                               for a in (rows, cols, tfs, dl))
        df = np.bincount(cols, minlength=V).astype(np.float64)
        idf = np.log(1.0 + (N - df + 0.5) / (df + 0.5))
        avgdl = float(dl.mean()) if N else 1.0
        norm = k1 * (1.0 - b + b * dl[rows] / avgdl)
        w = (idf[cols] * tfs * (k1 + 1.0) / (tfs + norm)).astype(np.float32)
        W = sp.csc_matrix((w, (rows, cols)), shape=(N, V), dtype=np.float32)
        meta = {"n_passages": N, "n_terms": V, "n_postings": int(len(w)), "k1": k1, "b": b, "title_weight": title_weight,
                "avgdl": avgdl, "seconds": round(time.time() - t0, 1), "passages_file": name}
        idx = cls(W, vocab, titles, np.frombuffer(offsets, dtype=np.int64), os.path.join(out_dir, name), meta)
        idx.save(out_dir)
        for f in os.listdir(out_dir):                       # keep the new texts and the ones just replaced; older ones go
            if re.fullmatch(r"passages(-\d+)?\.jsonl", f) and f not in (name, os.path.basename(before)):
                try:
                    os.remove(os.path.join(out_dir, f))
                except OSError:
                    pass                                    # still open somewhere (Windows): next time
        print(f"[bm25] built {N:,} passages x {V:,} terms ({meta['n_postings']:,} postings) in {meta['seconds']}s -> {out_dir}")
        return idx

    def save(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        sp.save_npz(os.path.join(out_dir, "weights.npz"), self.W, compressed=False)
        terms = [None] * len(self.vocab)
        for t, i in self.vocab.items():
            terms[i] = t
        json.dump(terms, open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8"), ensure_ascii=False)
        json.dump(self.titles, open(os.path.join(out_dir, "titles.json"), "w", encoding="utf-8"), ensure_ascii=False)
        np.save(os.path.join(out_dir, "offsets.npy"), np.asarray(self.offsets, dtype=np.int64))
        json.dump(self.meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)

    @classmethod
    def load(cls, d):
        W = sp.load_npz(os.path.join(d, "weights.npz")).tocsc()
        terms = json.load(open(os.path.join(d, "vocab.json"), encoding="utf-8"))
        titles = json.load(open(os.path.join(d, "titles.json"), encoding="utf-8"))
        offsets = np.load(os.path.join(d, "offsets.npy"))
        meta = json.load(open(os.path.join(d, "meta.json")))
        return cls(W, {t: i for i, t in enumerate(terms)}, titles, offsets, passages_file(d, meta), meta)

    def query_norm(self, terms):
        """Sum over the query's known terms of that term's largest weight in this shard — the score a passage would
        get if it were the best possible match for every term. Dividing by it makes scores comparable across shards
        of very different size (a 2-passage module vs 5M leads), which raw BM25 sums are not."""
        cm = getattr(self, "_colmax", None)
        if cm is None:
            W = self.W.tocsc() if not sp.isspmatrix_csc(self.W) else self.W
            cm = np.zeros(W.shape[1], dtype=np.float32)
            ptr, dat = W.indptr, W.data
            nz = np.diff(ptr) > 0
            cm[nz] = np.maximum.reduceat(dat, ptr[:-1][nz]) if dat.size else 0
            self._colmax = cm
        ids = [self.vocab[t] for t in terms if t in self.vocab]
        return float(cm[ids].sum()) if ids else 0.0

    # ---------------------------------------------------------------- query
    def _title_key(self, title):
        return tuple(sorted(set(analyze(clean_title(title)))))

    def title_matches(self, query: str):
        """Passages whose title has exactly the query's content words ("Tell me about Belgrade." -> "Belgrade"),
        so an article about the thing itself outranks articles that merely mention it often."""
        self.warm()
        return self._title_index.get(tuple(sorted(set(analyze(query)))), [])

    def warm(self, log=None):
        """Build the title lookups once (≈1 min for 5M titles). Thread-safe: the dict is published only when complete,
        so a second query never iterates a half-built index."""
        if getattr(self, "_title_index", None) is None:
            import threading
            lock = self.__dict__.setdefault("_warm_lock", threading.Lock())
            with lock:
                if getattr(self, "_title_index", None) is None:
                    t0 = time.time(); ti = {}
                    for i, t in enumerate(self.titles):
                        ti.setdefault(self._title_key(t), []).append(i)
                    tt = {}
                    for key, idxs in ti.items():
                        for term in key:
                            tt.setdefault(term, []).extend(idxs)
                    self._title_terms = tt; self._title_index = ti
                    if log:
                        log(f"title index ready: {len(ti):,} keys in {time.time() - t0:.0f}s")

    def title_coverage(self, terms):
        """How well each title explains the query: (shared words / title words) x (shared words / query words).
        "When was Albert Einstein born?" -> "Albert Einstein" 0.67, "Albert Einstein Square" 0.44, "Einstein" 0.33;
        an exact title scores 1. Candidates are titles sharing at least one content word with the query."""
        self.warm()
        qs = set(terms)
        shared = {}
        for term in qs:
            for i in self._title_terms.get(term, []):
                shared[i] = shared.get(i, 0) + 1
        out = {}
        for i, n in shared.items():
            klen = len(self._title_key(self.titles[i]))
            out[i] = (n / max(1, klen)) * (n / max(1, len(qs)))
        return out

    def correct(self, term: str):
        """A query word that is not in the index -> the most frequent index term within one edit
        ("churchhill" -> "churchill"); the word itself if nothing is close. Norvig-style candidate generation."""
        if term in self.vocab or len(term) < 4:
            return term
        if getattr(self, "_df", None) is None:
            self._df = np.diff(self.W.indptr)                   # documents per term (CSC columns)
        letters = "abcdefghijklmnopqrstuvwxyz0123456789"
        splits = [(term[:i], term[i:]) for i in range(len(term) + 1)]
        cands = {a + b[1:] for a, b in splits if b} | {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1} \
            | {a + c + b[1:] for a, b in splits if b for c in letters} | {a + c + b for a, b in splits for c in letters}
        best = max((self._df[self.vocab[c]], c) for c in cands if c in self.vocab) if any(c in self.vocab for c in cands) else None
        return best[1] if best else term

    def prominence(self, title, max_terms=3):
        """How many passages mention all the (rarest) words of this title — a cheap prior for which namesake a question
        means ("Albert Einstein" co-occurs in thousands of leads, "Dan Einstein" in a handful). Column intersection on the
        BM25 matrix; no extra index."""
        terms = [t for t in analyze(str(title)) if t in self.vocab]   # disambiguator words and initials count: "Kennedy (musician)" = kennedy ∩ musician, "John F. Kennedy" = john ∩ f ∩ kennedy
        if not terms:
            return 0
        cols = sorted({self.vocab[t] for t in terms}, key=lambda c: self.W.indptr[c + 1] - self.W.indptr[c])[:max_terms]
        rows = None
        for c in cols:
            r = self.W.indices[self.W.indptr[c]:self.W.indptr[c + 1]]
            rows = r if rows is None else np.intersect1d(rows, r, assume_unique=True)
            if len(rows) == 0:
                break
        return int(len(rows))

    def search(self, query: str, k=5, exclude=()):
        """-> list of (score, passage_index), best first; empty if no query term is in the index.
        Misspelled words are corrected (one edit); exact title matches are put first."""
        terms = [self.correct(t) for t in analyze(query)]
        ids = sorted({self.vocab[t] for t in terms if t in self.vocab})
        if not ids:
            return []
        scores = np.asarray(self.W[:, ids].sum(axis=1)).ravel()
        self.title_matches(" ".join(terms))                     # builds the title index on first use
        top = float(scores.max()) + 1.0
        for i, cov in self.title_coverage([t for t in terms if t in self.vocab]).items():
            scores[i] += top * cov * cov * (2.0 if "(" not in self.titles[i] else 1.0)  # squared: 1/3 of a title adds little   # exact title: 2x top; "Paris" > "Paris (album)";
        for e in exclude:
            scores[e] = 0.0
        kk = min(k, len(scores))
        top = np.argpartition(-scores, kk - 1)[:kk]
        top = top[np.argsort(-scores[top])]
        return [(float(scores[i]), int(i)) for i in top if scores[i] > 0]

    _read_lock = threading.Lock()

    def passage(self, i: int):
        # one file handle, several threads (chat, gym, collectors): seek + read must not interleave, or a line is read
        # from the middle and fails to parse
        with BM25Index._read_lock:
            if self._fh is None:
                self._fh = open(self.passages_path, encoding="utf-8")
            self._fh.seek(int(self.offsets[i]))
            line = self._fh.readline()
        return json.loads(line)

    def retrieve(self, question: str, k=1, max_words=None):
        """Passages for a chat turn: top-k, optionally re-cut shorter so they fit the model's context."""
        out = []
        for score, i in self.search(question, k):
            p = self.passage(i)
            if max_words:
                p["text"] = cut_words(p["text"], max_words)
            p["score"] = round(score, 3); p["index"] = i
            out.append(p)
        return out


class MultiIndex:
    """Several BM25 shards behind one index interface: the general lead index plus domain shards with full article text
    (medical, …). Passage ids are concatenated (shard offsets); search merges the shards' own scores; a shard with full
    text is boosted a little for its own titles so "side effects of metformin" reads the medical article, not the lead.
    Every method the chat uses — titles, passage, search, retrieve, title_matches, title_coverage, prominence, warm —
    is delegated with offset arithmetic. Shards are (name, index, weight)."""

    def __init__(self, shards, tiers=None):
        self.shards = shards                                  # [(name, BM25Index, weight)]
        self.tiers = tiers or {}                              # shard name -> credibility tier (1 best … 3), rule 3.2
        self.offsets = []
        off = 0
        for _, ix, _ in shards:
            self.offsets.append(off); off += len(ix)
        self.n = off
        self.titles = _ConcatTitles([ix.titles for _, ix, _ in shards])
        lex = getattr(shards[0][1], "bm25", shards[0][1])     # a Hybrid shard keeps its BM25 for title work
        self.vocab = lex.vocab
        self.W = lex.W                                        # prominence falls back to the first (largest) shard
        self.bm25 = self                                      # chat asks getattr(index, "bm25", index) for title lookups

    def __len__(self):
        return self.n

    def remount(self, name, ix, weight, tier=None):
        """Add or replace one shard in place (it goes last); offsets and titles are recomputed. Used for the
        personal and chat shards, which change while the app runs — a few seconds instead of reloading everything."""
        self.shards = [s for s in self.shards if s[0] != name] + [(name, ix, weight)]
        if tier is not None:
            self.tiers[name] = tier
        self.offsets = []
        off = 0
        for _, sh, _ in self.shards:
            self.offsets.append(off); off += len(sh)
        self.n = off
        self.titles = _ConcatTitles([sh.titles for _, sh, _ in self.shards])

    def unmount(self, name):
        if any(s[0] == name for s in self.shards):
            self.shards = [s for s in self.shards if s[0] != name]
            self.offsets = []
            off = 0
            for _, sh, _ in self.shards:
                self.offsets.append(off); off += len(sh)
            self.n = off
            self.titles = _ConcatTitles([sh.titles for _, sh, _ in self.shards])

    def _where(self, i):
        for (name, ix, w), off in zip(reversed(self.shards), reversed(self.offsets)):
            if i >= off:
                return ix, i - off
        raise IndexError(i)

    def passage(self, i):
        ix, j = self._where(int(i))
        return ix.passage(j)

    def warm(self, log=None):
        for _, ix, _ in self.shards:
            getattr(ix, "bm25", ix).warm(log)

    def search(self, query, k=5, exclude=()):
        """Each shard's scores are divided by that shard's best-possible score for the query (query_norm) before the
        shard weight is applied, so a small module can win on the terms it actually has."""
        out = []
        terms = analyze(query)
        for (name, ix, w), off in zip(self.shards, self.offsets):
            lex = getattr(ix, "bm25", ix)
            if not hasattr(lex, "query_norm"):
                continue
            tt = [lex.correct(t) if hasattr(lex, "correct") else t for t in terms]
            known = sum(1 for t in tt if t in lex.vocab)
            norm = lex.query_norm(tt)
            if norm <= 0 or not tt:
                continue
            cover = known / len(tt)                           # a shard that knows one word of three cannot win on it
            for sc, j in ix.search(query, k):
                out.append((sc / norm * cover * w, j + off))
        out.sort(key=lambda x: -x[0])
        return out[:k]

    def retrieve(self, question, k=1, max_words=None):
        out = []
        for score, i in self.search(question, k):
            p = self.passage(i)
            if max_words:
                p["text"] = cut_words(p["text"], max_words)
            p["score"] = round(score, 3); p["index"] = i
            out.append(p)
        return out

    def title_matches(self, query):
        out = []
        for (name, ix, w), off in zip(self.shards, self.offsets):
            out += [j + off for j in getattr(ix, "bm25", ix).title_matches(query)]
        return out

    def title_coverage(self, terms):
        out = {}
        for (name, ix, w), off in zip(self.shards, self.offsets):
            for j, c in getattr(ix, "bm25", ix).title_coverage(terms).items():
                out[j + off] = c
        return out

    def tier_of_title(self, title):
        """The best (lowest) tier among shards that hold an article with this title; 2 (encyclopaedia) by default."""
        best = None
        title = clean_title(str(title))
        for name, ix, _ in self.shards:
            lex = getattr(ix, "bm25", ix)
            try:
                if lex.title_matches(title):
                    t = self.tiers.get(name, 2)
                    best = t if best is None else min(best, t)
            except Exception:
                continue
        return 2 if best is None else best

    def prominence(self, title, max_terms=3):
        return getattr(self.shards[0][1], "bm25", self.shards[0][1]).prominence(title, max_terms)

    def correct(self, term):
        return getattr(self.shards[0][1], "bm25", self.shards[0][1]).correct(term)


class _ConcatTitles:
    """Read-only concatenation of the shards' title lists (indexing, len, iteration) without copying 5M strings."""

    def __init__(self, parts):
        self.parts = parts
        self.bounds = []
        off = 0
        for p in parts:
            off += len(p); self.bounds.append(off)
        self.n = off

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(self.n))]
        i = int(i)
        if i < 0:
            i += self.n
        prev = 0
        for p, b in zip(self.parts, self.bounds):
            if i < b:
                return p[i - prev]
            prev = b
        raise IndexError(i)

    def __iter__(self):
        for p in self.parts:
            yield from p


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--wiki", action="append", required=True, help="jsonl with title/text per line (repeatable)")
    b.add_argument("--out", required=True)
    b.add_argument("--max_words", type=int, default=100)
    b.add_argument("--per_doc", type=int, default=1, help="passages (paragraphs) indexed per article")
    b.add_argument("--min_words", type=int, default=20)
    b.add_argument("--max_passages", type=int, default=0, help="0 = all")
    s = sub.add_parser("search")
    s.add_argument("--index", required=True)
    s.add_argument("--q", required=True)
    s.add_argument("-k", type=int, default=3)
    e = sub.add_parser("eval")
    e.add_argument("--index", required=True)
    e.add_argument("--wiki", action="append", required=True, help="articles to draw gold queries from (repeatable)")
    e.add_argument("--n", type=int, default=2000)
    e.add_argument("--out", default=None, help="write the scoreboard JSON here")
    e.add_argument("--queries", default=None, help="reuse / save the query set (default <index>/eval_queries.jsonl)")
    args = ap.parse_args(argv)
    if args.cmd == "eval":
        idx = BM25Index.load(args.index)
        qpath = args.queries or os.path.join(args.index, "eval_queries.jsonl")
        if os.path.exists(qpath):
            queries = [json.loads(l) for l in open(qpath, encoding="utf-8")]
        else:
            queries = make_eval_queries(args.wiki, args.n)
            with open(qpath, "w", encoding="utf-8") as fh:
                for q in queries:
                    fh.write(json.dumps(q, ensure_ascii=False) + "\n")
        t0 = time.time()
        res = recall_at_k(lambda q, k: [idx.titles[i] for _, i in idx.search(q, k)], queries)
        res["system"] = "bm25"; res["ms_per_query"] = round(1000 * (time.time() - t0) / max(len(queries), 1), 2)
        print(json.dumps(res, indent=1))
        if args.out:
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            json.dump(res, open(args.out, "w"), indent=1)
        return
    if args.cmd == "build":
        def pairs():
            n = 0
            for path in args.wiki:
                for pair in iter_wiki_passages(path, args.max_words, args.per_doc, args.min_words):
                    yield pair
                    n += 1
                    if args.max_passages and n >= args.max_passages:
                        return
        BM25Index.build(pairs(), args.out)
    else:
        idx = BM25Index.load(args.index)
        t0 = time.time()
        hits = idx.retrieve(args.q, k=args.k)
        print(f"[bm25] {len(idx):,} passages, query terms {analyze(args.q)}, {1000*(time.time()-t0):.1f} ms")
        for h in hits:
            print(f"{h['score']:7.3f}  {h['title']}: {h['text'][:160]}{'...' if len(h['text']) > 160 else ''}")


if __name__ == "__main__":
    main()
