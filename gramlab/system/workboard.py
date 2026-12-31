"""The shared board: gramlab's tools leave work for each other here and never call one another (docs/TOOLS.md).

  examiner   asks, receives, grades; an answer that is nowhere in the library becomes a task for the collector
  collector  takes the task, reads the whole article, and hands the questions back
  examiner   asks those questions again: did it help?

If one tool stops, the others go on and the work waits. One SQLite file: <data>/board/board.sqlite.
Exam questions (the 400 and the 100) never reach the board: nothing may be collected for them.
"""
import json, re, sqlite3, threading, time
from pathlib import Path

LATE = 3600                     # a task taken an hour ago and not finished is free again
TRIES = 3
_lock = threading.Lock()

SCHEMA = """
create table if not exists tasks(id integer primary key, kind text, subject text, detail text, by_tool text, weight real, state text default 'open', tries integer default 0,
  created real, taken real, finished real, result text, unique(kind, subject));
create index if not exists open_tasks on tasks(kind, state, weight);
create table if not exists log(at real, tool text, what text);
"""


class Board:
    def __init__(self, d):
        self.path = Path(d) / "board" / "board.sqlite"; self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._c() as c: c.executescript(SCHEMA)

    def _c(self):
        c = sqlite3.connect(self.path, timeout=30, isolation_level=None); c.execute("pragma journal_mode=wal"); c.execute("pragma synchronous=normal"); return _Closing(c)

    # ---- work
    def post(self, kind, subject, by, detail=None, weight=1.0):
        """Leave a task. The same task again only gains weight and detail; a finished one is not opened again. True when it is new or still open."""
        subject = re.sub(r"\s+", " ", str(subject)).strip()[:300]
        if not subject: return False
        with _lock, self._c() as c:
            r = c.execute("select id, state, detail, weight from tasks where kind=? and subject=?", (kind, subject)).fetchone()
            if r is None:
                c.execute("insert into tasks(kind, subject, detail, by_tool, weight, created) values(?,?,?,?,?,?)", (kind, subject, json.dumps(detail or [], ensure_ascii=False), by, weight, time.time())); return True
            if r[1] not in ("open", "taken"): return False
            old = json.loads(r[2]); new = [x for x in detail or [] if x not in old]
            if new: c.execute("update tasks set detail=?, weight=? where id=?", (json.dumps((old + new)[:40], ensure_ascii=False), r[3] + weight, r[0]))
            return True

    def take(self, kinds, n=1, before=None):
        """The heaviest free tasks of these kinds; they are yours for an hour. before: only those left before this time."""
        q = ",".join("?" * len(kinds)); now = time.time(); out = []
        with _lock, self._c() as c:
            c.execute("begin immediate")
            for r in c.execute(f"select id, kind, subject, detail, by_tool, weight, tries, created from tasks where kind in ({q}) and (state='open' or state='taken' and taken<?) and created<? order by weight desc, id limit ?", (*kinds, now - LATE, before or now + 1, n)).fetchall():
                c.execute("update tasks set state='taken', taken=?, tries=tries+1 where id=?", (now, r[0])); out.append({"id": r[0], "kind": r[1], "subject": r[2], "detail": json.loads(r[3]), "by": r[4], "weight": r[5], "tries": r[6] + 1, "created": r[7]})
            c.execute("commit")
        return out

    def finish(self, task, result=""):
        with _lock, self._c() as c: c.execute("update tasks set state='done', finished=?, result=? where id=?", (time.time(), str(result)[:300], task["id"]))

    def give_back(self, task, why="", again=True):
        """not done: free again, or given up after three tries; again=True does not count the try (no connection, a pause)"""
        with _lock, self._c() as c:
            if again: c.execute("update tasks set state='open', tries=tries-1, result=? where id=?", (str(why)[:300], task["id"]))
            else: c.execute("update tasks set state=?, finished=?, result=? where id=?", ("open" if task["tries"] < TRIES else "gave up", None if task["tries"] < TRIES else time.time(), str(why)[:300], task["id"]))

    def log(self, tool, what):
        with _lock, self._c() as c: c.execute("insert into log values(?,?,?)", (time.time(), tool, str(what)[:300])); c.execute("delete from log where rowid < (select max(rowid) from log) - 2000")

    # ---- to look at
    def status(self):
        with self._c() as c:
            K = {}
            for k, s, n in c.execute("select kind, state, count(*) from tasks group by 1, 2"): K.setdefault(k, {})[s] = n
            again = dict(c.execute("select result, count(*) from tasks where kind='ask again' and state='done' group by 1")); day = time.time() - 86400
            return {"tasks": K, "asked_again": {"right now": again.get("right", 0), "still wrong": sum(v for k, v in again.items() if k != "right")}, "today": {k: n for k, n in c.execute("select kind, count(*) from tasks where state='done' and finished>? group by 1", (day,))},
                    "next": [{"kind": k, "subject": s, "questions": len(json.loads(x))} for k, s, x in c.execute("select kind, subject, detail from tasks where state='open' and kind in ('read','find') order by weight desc, id limit 8")],
                    "last": [{"when": time.strftime("%m-%d %H:%M", time.localtime(f)), "kind": k, "subject": s, "result": r} for f, k, s, r in c.execute("select finished, kind, subject, result from tasks where finished is not null order by finished desc limit 12")],
                    "log": [{"when": time.strftime("%m-%d %H:%M", time.localtime(a)), "tool": t, "what": w} for a, t, w in c.execute("select at, tool, what from log order by rowid desc limit 12")]}


class _Closing:
    """sqlite3's own 'with' commits but leaves the file open; Windows then cannot copy or move it"""
    def __init__(self, c): self.c = c
    def __enter__(self): return self.c
    def __exit__(self, *e): self.c.close()


# ------------------------------------------------------------------ what the examiner writes
def from_grade(board, item, r):
    """One graded practice question. Only 'the answer is nowhere in the library' is work for the collector."""
    if r.get("grade") != "no_data": return None
    from .dialogue import missing_words
    from ..retrieval import clean_title
    q, note = item["question"], [{"id": item.get("id", ""), "question": item["question"], "answer": item["answer"][:4], "topic": item.get("topic", "")}]
    t = re.sub(r"\s+[—–]\s.*$", "", r.get("title") or ""); fits = len(t) > 2 and not missing_words(clean_title(t), q)
    return ("read", t) if fits and board.post("read", t, "examiner", note) else None if fits else ("find", q) if board.post("find", q, "examiner", note, .5) else None


def from_chat(board, question, answer, allowed):
    """A question of yours that found no good answer. Only when reading Wikipedia is switched on; never a question about yourself (the same rule as live reading)."""
    weak = answer.kind == "none" or str(answer.why).startswith("weak fit")
    if not allowed or not weak or answer.qtype in ("complaint", "chat", "greeting") or re.search(r"\b(?:i|i'm|my|me|mine|myself|we|our|us)\b", question, re.I) or len(question.split()) < 2: return False
    return board.post("find", question, "you", [{"question": question}], 100.0)


def fill_from_results(board, rows):
    """once: what earlier passes already know"""
    last = {}
    for r in rows: last[r["question"]] = r
    n = 0
    for r in last.values():
        if r.get("id") and not str(r["id"]).startswith("h"): n += bool(from_grade(board, r, r))
    return n


# ------------------------------------------------------------------ what the collector does with it
def collect(board, project, n=6):
    """The 'asked-for' reading list: whole articles that somebody needed. Returns how many were stored."""
    T = board.take(("read", "find"), n); got = 0; have = stored_titles(project)
    from .project import Project
    from . import gate
    import urllib.parse
    deep, since = gate.titles(project.d)
    for k, t in enumerate(T):
        try:
            titles = [t["subject"]] if t["kind"] == "read" else search(project, t["subject"]); stored = []; no = []
            for title in titles[:1 if t["kind"] == "read" else 3]:
                if stored: break
                if title.lower() in deep:                         # it came whole with the big library
                    if t["created"] < since: stored.append(title)
                    continue
                if title.lower() in have: continue
                real, text, src = project.fetch("https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")))
                if real.lower() in set(project.state.get("list_done", [])): have |= {title.lower(), real.lower()}; continue
                if t["kind"] == "find" and not fits(real, text, t["subject"], t["detail"]): no.append(real); continue
                have |= {title.lower(), real.lower()}
                project.record(real, text, src); project.state["accepted"] += 1; project.state["fetched"] += 1; got += 1; stored.append(real); project.state["list_done"] = sorted(set(project.state.get("list_done", [])) | {title.lower(), real.lower()})
                project.add_titles([real], why=f"asked for: {t['by']}")
            board.finish(t, "stored: " + ", ".join(stored) if stored else "looked at, no answer there, not stored: " + ", ".join(no) if no else "already in the library: the answer is not in this article" if titles else "Wikipedia has nothing for these words")
            if stored:
                for x in t["detail"]:
                    if x.get("answer"): board.post("ask again", x["question"], "collector", [{**x, "article": stored[0]}])
        except Project.Cooling:
            for x in T[k:]: board.give_back(x, "Wikipedia asked for a pause")
            break
        except Exception as e:
            m = str(e); net = any(s in m for s in ("getaddrinfo", "timed out", "refused", "reset", "unreachable", "Temporary failure", "EOF occurred", "RemoteDisconnected", "429", "503"))
            if net:
                Project.cool_down("https://en.wikipedia.org/", 120)
                for x in T[k:]: board.give_back(x, f"paused: {m[:80]}")
                break
            board.give_back(t, m[:200], again=False)
    return got, len(T)


def fits(title, text, question, detail=()):
    """Is a searched article worth storing? One passage of it has to speak about the question and, for a practice question, hold its answer."""
    from .dialogue import content, missing_words
    from .gym import has_answer
    Q = [(x.get("question") or question, x.get("answer")) for x in detail or ()] or [(question, None)]; w = (text or "").split()
    for i in range(0, max(1, len(w)), 80):
        p = f"{title} " + " ".join(w[i:i + 160])
        if any((not a or has_answer(p, a)) and len(missing_words(q, p)) <= len(content(q)) * .4 for q, a in Q): return True
    return False


def tidy(board, project):
    """Articles an older search stored although they do not fit are set aside (set-aside.jsonl.txt beside the list; nothing is thrown away)."""
    R = project.records(); by = {x["title"]: x for x in R}; good, bad = set(), {}
    with board._c() as c: T = c.execute("select kind, subject, detail, result from tasks where result like 'stored: %'").fetchall()
    for k, s, x, res in T:
        for title in [t for t in by if t in res]:
            if k == "read" or fits(title, by[title]["text"], s, json.loads(x)): good.add(title)
            else: bad[title] = 1
    bad = set(bad) - good
    if bad:
        f = project.mod_dir / f"{project.name}.jsonl"; new = f.with_suffix(".new"); line = lambda x: json.dumps(x, ensure_ascii=False) + "\n"
        with open(f.parent / "set-aside.jsonl.txt", "a", encoding="utf-8") as h: h.writelines(line(x) for x in R if x["title"] in bad)
        with open(new, "w", encoding="utf-8") as h: h.writelines(line(x) for x in R if x["title"] not in bad)
        new.replace(f); low = {t.lower() for t in bad}; project.state["list_done"] = [t for t in project.state.get("list_done", []) if t not in low]
        project.state["built_at"] = project.state["accepted"] - 60; project.save(); board.log("collector", f"set aside {len(bad)} articles that do not fit their question; {len(R) - len(bad)} stay")
    return len(bad)


def stored_titles(project):
    """What some reading list has really read (a title that is only planned does not count)."""
    out = set(project.state.get("list_done", []))
    for f in project.dir.parent.glob("*/project.json"):
        if f.parent != project.dir:
            try: out |= set(json.loads(f.read_text(encoding="utf-8")).get("list_done", []))
            except (OSError, ValueError): pass
    return out


def repair(board, project):
    """tasks closed as 'already in the library' although the article was only planned are opened again"""
    have = stored_titles(project); n = 0
    with _lock, board._c() as c:
        for i, s in c.execute("select id, subject from tasks where kind='read' and state='done' and result like 'already%'").fetchall():
            if s.lower() not in have: c.execute("update tasks set state='open', tries=0, finished=null, result='' where id=?", (i,)); n += 1
    return n


def ask_about(board, titles):
    """A library with whole articles came: every question that waits for, or got nothing from, one of them is asked again."""
    n = 0
    with board._c() as c: R = c.execute("select subject, detail from tasks where kind='read'").fetchall()
    for s, x in R:
        if s.lower() in titles:
            for q in json.loads(x):
                if q.get("answer"): n += board.post("ask again", q["question"], "gatekeeper", [{**q, "article": s}])
    return n


def search(project, q):
    """Titles Wikipedia finds for a question; the words that only ask are left out."""
    import urllib.parse
    w = re.sub(r"[^\w\s'.-]", " ", q); w = re.sub(r"\b(?:who|what|when|where|which|why|how|is|are|was|were|did|does|do|the|a|an|of|in|on|to|for|by|has|have|had|many|much|long|name|called)\b", " ", w, flags=re.I)
    j = project._api(urllib.parse.urlencode({"action": "query", "format": "json", "list": "search", "srlimit": 3, "srnamespace": 0, "srsearch": re.sub(r"\s+", " ", w).strip() or q}))
    return [x["title"] for x in (j.get("query") or {}).get("search", []) if not re.search(r"\(disambiguation\)$|^List of lists", x["title"])]
