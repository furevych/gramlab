"""Wide pools for the comparison on Kaggle. Run: python tests/test_pools.py"""
import gzip, json, sys, tempfile, threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gramlab.system import pools
from gramlab.system.chat import Chat
from gramlab.system.gym import Gym
from gramlab.retrieval import BM25Index, MultiIndex

bad = 0
def ok(what, x, detail=""):
    global bad; bad += not x; print("ok  " if x else "BAD ", what, "" if x else detail)


class Picker:
    def scores(self, q, P, batch=10): return [sum(w in f"{t} {x}".lower() for w in q.lower().split()) + .1 for t, x in P]
class Reader:
    weight, sure = .5, 5
    def read(self, q, P, batch=8): return [(1.0, 0, 5) for _ in P]


def main():
    d = Path(tempfile.mkdtemp()); pub = [("Vessel (structure)", "The Vessel at Hudson Yards was designed by Thomas Heatherwick in 2016."), ("Vessel (structure)", "It has many flights of stairs and landings for visitors in the city.")] + [(f"Thing {i}", f"Thing number {i} is a vessel of water in the yard.") for i in range(30)]
    general = BM25Index.build(iter(pub), str(d / "bm25")); mine = BM25Index.build(iter([("My diary", "The vessel hudson yards visit with my doctor was private.")]), str(d / "bm25_user"))
    BM25Index.build(iter([("Hudson Yards", "Hudson Yards holds the Vessel, designed by Heatherwick Studio.")] + [(f"Deep {i}", f"deep vessel {i}") for i in range(5)]), str(d / "bm25_deep-1")); (d / "bm25_deep-1" / "OFF").write_text("x")
    chat = Chat(index=MultiIndex([("general", general, 1.0), ("user", mine, 1.3)])); chat.picker, chat.span_reader = Picker(), Reader()
    ok("an article with brackets in its title is opened", len(chat.article_passages("Vessel (structure)")) == 2); ok("... and no other one", not chat.article_passages("Vessel"))
    g = Gym(d, lambda: chat, threading.Lock(), rev="t"); Q = pools.questions(g, 50); exam = {h["question"] for h in g.hold}
    ok("fifty practice questions, always the same", len(Q) == 50 and Q == pools.questions(g, 50)); ok("no exam question", not exam & {x["question"] for x in Q})
    g.append("candidates.jsonl", {"id": Q[0]["id"]}); ok("nothing the picker was trained on", Q[0]["id"] not in {x["id"] for x in pools.questions(g, 50)})
    P = pools.pool(chat, "who designed the vessel at hudson yards", BM25Index.load(str(d / "bm25_deep-1"))); T = {x["title"] for x in P}
    ok("the answer is there, from both libraries", "Vessel (structure)" in T and any(x["src"] == "d" and x["title"] == "Hudson Yards" for x in P), P[:3]); ok("your own documents stay here", "My diary" not in T); ok("every passage has the picker's score", all("pick" in x for x in P)); ok("the reader's mark too", sum("read" in x for x in P) == min(60, len(P)))
    g.state["pools"] = st = {"on": True, "cursor": 0, "n": 3}; n = 0
    while pools.step(g, st): n += 1
    R = [json.loads(l) for l in open(g.dir / "pools.jsonl", encoding="utf-8")]; ok("three questions written", n == 3 == len(R) and all(r["now"]["grade"] in ("right", "wrong") for r in R), (n, R[:1]))
    calls = []; said = pools.upload(g, run=lambda *a: calls.append(a) or ((1, "404 not found") if a[1] == "status" else (0, "created"))); ok("a new data set, not public", said == "created" and calls[-1][1] == "create" and "-u" not in calls[-1] and "--public" not in calls[-1], calls)
    calls.clear(); pools.upload(g, run=lambda *a: calls.append(a) or (0, "ready")); ok("the second time a new version", calls[-1][1] == "version"); ok("the packed file is whole", len(gzip.open(g.dir / "pools-kaggle" / "pools.jsonl.gz").read().splitlines()) == 3)
    # wide reading: the separate library is asked too, the exam knows the setting, and switching it off brings the old way back
    from gramlab.system import reading
    from gramlab.system.questions import understand
    q = "who designed the vessel at hudson yards"; seen = []
    class Marks(Reader):
        def answer(self, q, P, s): seen.append({t for t, _ in P}); return None
    chat.span_reader = Marks(); ok("usual: no label, no library", reading.attach(chat, d) == "" and chat.library is None); chat.ask(q); usual = seen[-1] if seen else set()
    reading.save(d, {"search": 100, "library": 50}); lab = reading.attach(chat, d); ok("wide: a label for the exam", lab == "wide 100-12x3-50 read 20 sure 14.5", lab); ok("it is sure later", chat.span_reader.sure == 14.5); ok("the library is loaded although it is switched off in the main search", chat.library is not None and len(chat.library) > 0)
    chat.opts = dict(chat.DEFAULTS); chat.read_picked(q, understand(q), None); wide = seen[-1]; ok("its passages are offered to the reader", "Hudson Yards" in wide, wide); ok("before they were not", "Hudson Yards" not in usual, usual)
    ok("a whole article of the library", len(reading.from_library(chat.library, "Hudson Yards")) == 1 and not reading.from_library(chat.library, "Nothing"))
    g.reading = lab; g.library = ""; ok("the exam's label", g.lib() == lab); reading.save(d, None); ok("and back", reading.attach(chat, d) == "" and chat.library is None and chat.reading is None and chat.span_reader.sure == 5)
    print("ALL OK" if not bad else f"{bad} BAD"); return bad


if __name__ == "__main__": sys.exit(main())
