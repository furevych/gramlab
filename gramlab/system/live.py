"""Reading Wikipedia live: when the computer is online, the encyclopedia's own search names a few articles and they are read
in full. The index on disk holds only the beginning of most articles, and that is where most missing answers were.

Everything read is kept in <data>/user/live/articles.sqlite, so a question asked again needs no network. One request at a time,
with a pause between them. The question's words are sent to Wikipedia; questions about yourself ("my", "I") never are.
Switch: the option "live" (box under the chat)."""
import json, re, socket, sqlite3, threading, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

API = "https://en.wikipedia.org/w/api.php?"
UA = {"User-Agent": "gramlab/0.2 (https://github.com/furevych/gramlab; personal research tool)"}
PERSONAL = re.compile(r"\b(?:my|mine|myself|me|i'm|i've|i'd|im)\b|\bi (?:have|had|am|was|feel|felt|take|took|need|want|can|should|do|did|get|got|think|live|work|weigh|sleep|eat|drink)\b|\b(?:should|can|do|am|if|could|must|may) i\b", re.I)
PAUSE, KEEP = 0.25, 20_000


def passages(title, text, words=95):
    """The article as passages of about `words` words, never cutting a sentence."""
    out, cur, n = [], [], 0
    for para in text.split("\n"):
        para = re.sub(r"\s+", " ", para).strip()
        if len(para.split()) < 5:                                   # a heading or an empty line starts a new passage
            if cur and n > words * .4:
                out.append(" ".join(cur)); cur, n = [], 0
            continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])", para):
            k = len(s.split())
            if cur and n + k > words:
                out.append(" ".join(cur)); cur, n = [], 0
            cur.append(s); n += k
    if cur:
        out.append(" ".join(cur))
    return [{"title": title, "text": t, "online": True} for t in out]


class Live:
    def __init__(self, d, get=None):
        p = Path(d) / "user" / "live"; p.mkdir(parents=True, exist_ok=True); self.lock = threading.Lock(); self.c = sqlite3.connect(p / "articles.sqlite", check_same_thread=False)
        self.c.execute("create table if not exists articles(asked text primary key, title text, got real, text text)"); self.c.execute("create table if not exists searches(q text primary key, got real, titles text)"); self.c.commit()
        self.down, self.last, self.get = 0.0, 0.0, get or self._get; self.requests = 0

    def _get(self, **k):
        """One API call, or None when the network does not answer (then it is left alone for a minute)."""
        if time.time() < self.down:
            return None
        time.sleep(max(0.0, self.last + PAUSE - time.time())); self.requests += 1
        try:
            with urllib.request.urlopen(urllib.request.Request(API + urllib.parse.urlencode({"format": "json", "maxlag": 5, **k}), headers=UA), timeout=8) as r:
                got = json.load(r)
            if (got.get("error") or {}).get("code") == "maxlag":
                self.down = time.time() + 10; return None
            return got
        except urllib.error.HTTPError as e:
            self.down = time.time() + (300 if e.code in (403, 429) else 60); return None
        except (OSError, ValueError, socket.timeout):
            self.down = time.time() + 60; return None
        finally:
            self.last = time.time()

    def search(self, q, n=3):
        """Titles that Wikipedia's own search finds for the question."""
        key = " ".join(q.lower().split())[:300]
        if PERSONAL.search(key):
            return []
        with self.lock:
            r = self.c.execute("select titles from searches where q=?", (key,)).fetchone()
            if r:
                return json.loads(r[0])[:n]
            got = self.get(action="query", list="search", srsearch=re.sub(r"[^\w\s'.-]", " ", key), srlimit=5, srprop="")
            if got is None:
                return []
            t = [x["title"] for x in got.get("query", {}).get("search", []) if "(disambiguation)" not in x["title"]]; self.c.execute("insert or replace into searches values(?,?,?)", (key, time.time(), json.dumps(t))); self.c.commit(); return t[:n]

    def article(self, title):
        """(real title, full text) or None."""
        key = title.lower().strip()
        with self.lock:
            r = self.c.execute("select title, text from articles where asked=?", (key,)).fetchone()
            if r:
                return r if r[1] else None
            got = self.get(action="query", prop="extracts", explaintext=1, redirects=1, titles=title)
            if got is None:
                return None
            pg = next(iter((got.get("query", {}).get("pages") or {}).values()), {}); text = re.sub(r"\n==+ (?:See also|References|External links|Further reading|Notes|Bibliography|Sources|Citations)[^\n]*\n.*$", "", pg.get("extract") or "", flags=re.S)
            self.c.execute("insert or replace into articles values(?,?,?,?)", (key, pg.get("title", title), time.time(), text)); n = self.c.execute("select count(*) from articles").fetchone()[0]
            if n > KEEP:
                self.c.execute("delete from articles where asked in (select asked from articles order by got limit ?)", (n - KEEP,))
            self.c.commit(); return (pg.get("title", title), text) if text else None

    def read(self, title):
        a = self.article(title); return passages(*a) if a else []

    def status(self):
        with self.lock:
            return {"articles": self.c.execute("select count(*) from articles where text<>''").fetchone()[0], "searches": self.c.execute("select count(*) from searches").fetchone()[0], "requests": self.requests, "waiting": max(0, round(self.down - time.time()))}
