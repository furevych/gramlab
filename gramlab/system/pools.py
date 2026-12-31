"""Wide pools for a fair comparison of pickers and readers (notebooks/gramlab-choose.ipynb).

For practice questions the picker has never seen: every passage the search of this computer could offer, much wider than the 20 the app reads,
with the scores the installed picker and reader give them, and whether the app's own answer was right today. Exam questions are never used.
Your own documents and chats are left out. The file goes as a PRIVATE data set to the Kaggle account of this computer (its own sign-in)."""
import gzip, json, random, re, subprocess, sys, time
from pathlib import Path

SET, N = "tarasfur/gramlab-pools", 1000
PRIVATE = ("user", "chat")


def shard_of(index, j):
    for (name, _, _), off in zip(reversed(index.shards), reversed(index.offsets)):
        if j >= off: return name
    return ""


def questions(gym, n=N, seed=11):
    """practice questions that were not in the picker's training file, always the same ones"""
    from .gym import read
    known = {r["id"] for r in read(gym.dir / "candidates.jsonl")}; exam = {re.sub(r"\W+", " ", h["question"].lower()).strip() for h in gym.hold + gym.science}
    Q = [it for it in gym.train if it["id"] not in known and re.sub(r"\W+", " ", it["question"].lower()).strip() not in exam]
    random.Random(seed).shuffle(Q); return Q[:n]


def pool(chat, q, deep=None, wide=100, per_article=12, articles=3):
    """-> [{src, rank, title, text, pick, read}]; src: s search, a whole article, d the same from the library that is switched off (search), e (article)"""
    from . import pick
    from ..retrieval import clean_title, section_base
    out, seen = [], set(); index = chat.index
    if (getattr(chat, "_idf", None) or (None,))[0] is not index: chat._idf = (index, pick.Idf(index))
    def add(src, rank, x, j=None):
        if j is not None and hasattr(index, "shards") and shard_of(index, j) in PRIVATE: return
        text = re.sub(r"\s+", " ", x.get("text", "")).strip()[:700]; title = section_base(str(x.get("title", ""))); key = (title, text[:120])
        if text and key not in seen: seen.add(key); out.append({"src": src, "rank": rank, "title": title, "text": text})
    for r, (_, j) in enumerate(index.search(q, k=wide)): add("s", r, index.passage(j), j)
    if deep is not None:
        for r, (_, j) in enumerate(deep.search(q, k=wide // 2)): add("d", r, deep.passage(j))
    def score(a): 
        S = chat.picker.scores(q, [(x["title"], x["text"]) for x in out[a:]]) if len(out) > a else []
        for x, s in zip(out[a:], S): x["pick"] = round(float(s), 3)
    score(0); n0 = len(out); best = []
    for x in sorted(out, key=lambda x: -x["pick"]):
        if x["title"] not in best: best.append(x["title"])
        if len(best) == articles: break
    from .questions import understand
    u = understand(q)
    for n in (u.subject, u.patient):
        k = chat._title.get(n.lower().strip()) if n else None
        if k is not None and section_base(str(index.titles[k])) not in best: best.append(section_base(str(index.titles[k])))
    for t in best[:articles + 2]:
        A = [x for x in chat.article_passages(t, limit=400) if shard_of(index, x["index"]) not in PRIVATE] if hasattr(index, "shards") else chat.article_passages(t, limit=400)
        for r, (_, _, x) in enumerate(pick.best(q, A, chat._idf[1], top=per_article) if len(A) > per_article else [(0, "", y) for y in A]): add("a", r, x)
        if deep is not None:
            D = [deep.passage(i) for i in list(deep.title_matches(clean_title(t)))[:400]]; D = [x for x in D if section_base(str(x.get("title", ""))) == t]
            for r, (_, _, x) in enumerate(pick.best(q, D, chat._idf[1], top=per_article) if len(D) > per_article else [(0, "", y) for y in D]): add("e", r, x)
    score(n0); rd = getattr(chat, "span_reader", None)
    if rd is not None:
        top = sorted(range(len(out)), key=lambda i: -out[i]["pick"])[:60]
        for i, (s, a, b) in zip(top, rd.read(q, [(out[i]["title"], out[i]["text"]) for i in top])): out[i]["read"] = [round(float(s), 3), int(a), int(b)]
    return out


def step(gym, state):
    """one question; returns False when all are done"""
    f = gym.dir / "pools.jsonl"
    if getattr(gym, "_pool", None) is None:
        deep = None
        for p in sorted(gym.dir.parents[1].glob("bm25_deep-*")):
            if (p / "OFF").exists() and (p / "weights.npz").exists():
                from ..retrieval import BM25Index
                deep = BM25Index.load(str(p))
        gym._pool = (questions(gym, state.get("n", N)), deep)
    Q, deep = gym._pool; i = state["cursor"]
    if i >= len(Q): gym._pool = None; return False
    if i == 0: f.unlink(missing_ok=True)
    state["cursor"] = i + 1; it = Q[i]; chat = gym.get_chat(); t = time.time()
    with gym.ask_lock:
        now = gym.grade(chat, it, diagnose=False); t1 = time.time(); P = pool(chat, it["question"], deep)
    state["sec"] = round(.9 * state.get("sec", time.time() - t) + .1 * (time.time() - t), 2)
    gym.append("pools.jsonl", {"id": it["id"], "topic": it["topic"], "question": it["question"], "answer": it["answer"][:6], "now": {"grade": now["grade"], "unsure": bool(now.get("unsure")), "sec": round(t1 - t, 2)}, "pool": P})
    return True


def cli(*a, timeout=3600):
    r = subprocess.run([sys.executable, "-m", "kaggle", *a], capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace"); return r.returncode, (r.stdout or "") + (r.stderr or "")


def upload(gym, run=cli):
    """-> what Kaggle said. A new private data set, or a new version of it."""
    d = gym.dir / "pools-kaggle"; d.mkdir(exist_ok=True)
    with open(gym.dir / "pools.jsonl", "rb") as a, gzip.open(d / "pools.jsonl.gz", "wb", 6) as b:
        while x := a.read(1 << 20): b.write(x)
    rd = getattr(gym.get_chat(), "span_reader", None)
    (d / "about.json").write_text(json.dumps({"rev": gym.rev, "made": time.strftime("%Y-%m-%d %H:%M"), "reader_weight": getattr(rd, "weight", 0), "reader_sure": getattr(rd, "sure", 5)}), encoding="utf-8")
    (d / "dataset-metadata.json").write_text(json.dumps({"title": "gramlab pools", "id": SET, "licenses": [{"name": "other"}]}), encoding="utf-8")
    code, out = run("datasets", "status", SET)
    code, out = run("datasets", "version", "-p", str(d), "-m", f"gramlab {gym.rev}") if not code and "ready" in out.lower() else run("datasets", "create", "-p", str(d))
    return out.strip()[-300:]
