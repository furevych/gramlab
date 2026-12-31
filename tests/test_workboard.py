"""The shared board: examiner -> collector -> examiner. Run: python tests/test_workboard.py"""
import sys, tempfile, threading, time, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gramlab.system import workboard as W, project as P
from gramlab.system.gym import Gym

bad = 0
def ok(what, x, detail=""):
    global bad; bad += not x; print("ok  " if x else "BAD ", what, detail)


def main():
    d = Path(tempfile.mkdtemp()); b = W.Board(d)
    ok("new task", b.post("read", "Doctor  Who", "examiner", [{"question": "q1"}]) and b.status()["tasks"] == {"read": {"open": 1}}); b.post("read", "Doctor Who", "examiner", [{"question": "q2"}]); b.post("read", "Doctor Who", "examiner", [{"question": "q2"}]); b.post("read", "Mars", "examiner", [{"question": "q3"}])
    t = b.take(("read",))[0]; ok("asked for twice comes first, each question once", t["subject"] == "Doctor Who" and len(t["detail"]) == 2 and t["weight"] == 2.0); ok("nobody takes it a second time", [x["subject"] for x in b.take(("read",), 5)] == ["Mars"] and not b.take(("read",), 5))
    b.finish(t, "stored"); ok("finished work is not opened again", not b.post("read", "Doctor Who", "examiner", [{"question": "q9"}]))
    with b._c() as c: c.execute("update tasks set taken=? where subject='Mars'", (time.time() - 4000,))
    m = b.take(("read",))[0]; ok("a tool that died: its task is free after an hour", m["subject"] == "Mars" and m["tries"] == 2); b.give_back(m, "no connection"); ok("a pause is not a failure", b.take(("read",))[0]["tries"] == 2)
    e = W.Board(Path(tempfile.mkdtemp())); [e.post("read", f"a{i}", "x") for i in range(300)]; got = []; T = [threading.Thread(target=lambda: [got.extend(e.take(("read",), 3)) for _ in range(25)]) for _ in range(4)]; [t.start() for t in T]; [t.join() for t in T]; ok("four tools at once: every task once", len(got) == 300 == len({x["id"] for x in got}), len(got))
    # what becomes a task
    A = lambda kind="passage", why="", qtype="x": types.SimpleNamespace(kind=kind, why=why, qtype=qtype); it = {"id": "t1", "question": "who played the doctor in little house on the prairie", "answer": ["Kevin Hagen"], "topic": "general"}; d = Path(tempfile.mkdtemp()); b = W.Board(d)
    ok("right article, text too short: read it whole", W.from_grade(b, it, {"grade": "no_data", "title": "Little House on the Prairie"}) == ("read", "Little House on the Prairie")); ok("another article: search", W.from_grade(b, {**it, "question": "who divided the bible into chapters"}, {"grade": "no_data", "title": "Ceasefire"})[0] == "find"); ok("wrong sentence is not the collector's work", W.from_grade(b, it, {"grade": "right_article", "title": "X y"}) is None)
    ok("your question without an answer", W.from_chat(b, "who designed the vessel hudson yards", A("none"), True)); ok("... not about yourself", not W.from_chat(b, "when is my flight to london", A("none"), True)); ok("... not when reading Wikipedia is off", not W.from_chat(b, "who built the vessel", A("none"), False)); ok("... not when it was answered", not W.from_chat(b, "who built the vessel", A(), True)); ok("yours first", b.take(("read", "find"))[0]["by"] == "you")
    with b._c() as c: c.execute("update tasks set state='open' where by_tool='you'")
    # the collector, with a made-up Wikipedia
    pr = P.Project(d, "asked-for"); pr.state.update(mode="list", board=True, enabled=True); pages = {"Little House on the Prairie": "Kevin Hagen played the doctor, Hiram Baker. " * 40, "Vessel (structure)": "The Vessel at Hudson Yards was designed by Thomas Heatherwick. " * 40}; calls = []
    def fetch(u):
        import urllib.parse
        t = urllib.parse.unquote(u.rsplit("/", 1)[1]).replace("_", " "); calls.append(t)
        if t not in pages: raise ValueError(f"no Wikipedia article titled '{t}'")
        return t, pages[t], u
    pr.fetch = fetch; pr._api = lambda q: {"query": {"search": [{"title": "Vessel (structure)"}] if "vessel" in q.lower() else []}}; built = []; pr.build = lambda: built.append(1); r = pr.step_list()
    ok("both articles stored", r["stored"] == 2 and {x["title"] for x in pr.records()} == set(pages), r); s = b.status(); ok("nothing found is written down", any("nothing" in (x["result"] or "") for x in s["last"])); ok("the question is handed back", s["tasks"].get("ask again") == {"open": 1})
    pr.step_list(); ok("the index is rebuilt when nothing waits", built and pr.state["built_at"] == 2); b.post("read", "Vessel (structure)", "examiner", [{"question": "z", "answer": ["1"]}]); n = len(calls); pr.step_list(); ok("an article we have is not fetched again", len(calls) == n and "already" in b.status()["last"][0]["result"])
    other = P.Project(d, "history"); other.state.update(mode="list", list_done=["old war"]); other.save(); other.add_titles(["Planned Article", "Old War"]); b.post("read", "Planned Article", "examiner", [{"question": "p", "answer": ["1"]}]); b.post("read", "Old War", "examiner", [{"question": "o", "answer": ["1"]}]); pages["Planned Article"] = "text here. " * 30; r = pr.step_list(); ok("an article that is only planned is fetched, one that was read is not", r["stored"] == 1 and calls[-1] == "Planned Article")
    with b._c() as c: c.execute("update tasks set result='already in the library' where subject in ('Planned Article','Old War')"); c.execute("insert into tasks(kind, subject, detail, state, weight, created, result) values('read','Only Planned','[]','done',1,0,'already in the library')")
    ok("wrongly closed tasks open again", W.repair(b, pr) == 1 and b.status()["tasks"]["read"].get("open") == 1); pages["Only Planned"] = "x " * 50; pr.step_list(); ok("a new library: the questions about its articles are asked again", W.ask_about(b, {"old war"}) == 1)
    b.post("read", "Nowhere", "examiner"); [pr.step_list() for _ in range(4)]; ok("three tries, then given up", b.status()["tasks"]["read"].get("gave up") == 1)
    text = "The film Kill Bill was made in 2003. " * 20; Q = "when was the first two dollar bill made"; ok("an article about something else does not fit", not W.fits("Kill Bill: Volume 2", text, Q, [{"question": Q, "answer": ["1862"]}])); ok("the right one fits", W.fits("United States two-dollar bill", "The first two dollar bill was made in 1862.", Q, [{"question": Q, "answer": ["1862"]}])); ok("your own question has no known answer", W.fits("Vessel", "Thomas Heatherwick designed the Vessel at Hudson Yards.", "who designed the vessel hudson yards"))
    pages["Kill Bill: Volume 2"] = text; api = pr._api; pr._api = lambda q: {"query": {"search": [{"title": "Kill Bill: Volume 2"}]}}; b.post("find", Q, "examiner", [{"question": Q, "answer": ["1862"]}]); r = pr.step_list(); pr._api = api; ok("and is not stored", r["stored"] == 0 and any("not stored" in (x["result"] or "") for x in b.status()["last"]), r)
    pr.record("Kill Bill: Volume 2", text, "https://en.wikipedia.org/wiki/Kill_Bill:_Volume_2"); n = len(pr.records())
    with b._c() as c: c.execute("update tasks set result='stored: Kill Bill: Volume 2' where subject=?", (Q,))
    ok("an old misfit is set aside, the rest stays", W.tidy(b, pr) == 1 and len(pr.records()) == n - 1 and "Kill Bill" in (pr.mod_dir / "set-aside.jsonl.txt").read_text(encoding="utf-8")); ok("only once", W.tidy(b, pr) == 0)
    def cool(u): raise P.Project.Cooling("wikipedia cooling")
    b.post("read", "Later", "examiner"); pr.fetch = cool; pr.step_list(); ok("Wikipedia asks for a pause: the task waits", b.status()["tasks"]["read"].get("open") == 1)
    # the examiner asks again, and never writes exam questions
    g = Gym(d, lambda: None, threading.Lock(), board=b); g.state["since"] = 1; ok("not before the article can be searched", g.next_item().get("_task") is None); g.ready = time.time() + 1; g.state["since"] = 1; x = g.next_item(); ok("then the same question", x["question"] == it["question"] and x["answer"] == ["Kevin Hagen"])
    g.grade = lambda chat, item, **k: {"grade": "right", "title": "Little House on the Prairie", "text": "", "sec": 0}; g.next_item = lambda: x; g.step(); ok("and whether it helped", b.status()["asked_again"] == {"right now": 1, "still wrong": 0})
    before = b.status()["tasks"]; g.hold = g.hold[:5]; g.talk = g.science = []; seen = []; g.state["on"] = True; g.get_chat = lambda: types.SimpleNamespace(); g.grade = lambda chat, item, **k: seen.append(k) or {"grade": "no_data", "title": item["question"], "unsure": True}; g.measure(); ok("exam questions leave nothing on the board", len(seen) == 5 and b.status()["tasks"] == before)
    exam = {q["question"].lower() for q in Gym(d, None, None).hold}; ok("no practice question is an exam question", not exam & {q["question"].lower() for q in g.train})
    print("ALL OK" if not bad else f"{bad} BAD"); return bad


if __name__ == "__main__": sys.exit(main())
