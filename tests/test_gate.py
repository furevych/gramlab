"""The gatekeeper: brings a library, lets the exam decide. Run: python tests/test_gate.py"""
import json, sys, tempfile, time, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gramlab.retrieval import BM25Index
from gramlab.system import gate as G, workboard as W

bad = 0
def ok(what, x, detail=""):
    global bad; bad += not x; print("ok  " if x else "BAD ", what, detail)


def main():
    d = Path(tempfile.mkdtemp()); (d / "gym").mkdir(); gym = types.SimpleNamespace(dir=d / "gym", library=""); b = W.Board(d); loads = []; row = lambda lib, mode, right, sure=.1, marks="": (d / "gym" / "scores.jsonl").open("a").write(json.dumps({"mode": mode, "library": lib, "n": 400, "right": right, "confidently_wrong": sure, "marks": marks}) + "\n")
    cloud = {"files": "bm25_deep/info.json 1KB 2026-12-31 01:00", "n": 3, "broken": False}
    def cli(*a, timeout=0):
        if a[1] == "status": return 0, 'gramlab-deep has status "KernelWorkerStatus.COMPLETE"'
        if a[1] == "files": return 0, cloud["files"]
        out = Path(a[a.index("-p") + 1]) / "bm25_deep"; BM25Index.build([(f"Topic {i}", f"water and fact {i}") for i in range(cloud["n"])], str(out), log_every=0); (out / "info.json").write_text(json.dumps({"articles": 2, "passages": cloud["n"] + cloud["broken"], "built": "x"})); (out / "articles.txt").write_text("Mars\nLittle House"); return 0, ""
    g = G.Gate(d, b, gym, lambda: loads.append(gym.library), run=cli); row("", "offline", .34); row("", "online", .37)
    cloud["broken"] = True; m = g.look(); ok("a damaged library is refused", not g.bring(m) and G.active(d) is None and not loads); ok("... and not brought again", g.look() == ""); cloud.update(broken=False, files="bm25_deep/info.json 1KB 2026-12-31 02:00")
    m = g.look(); ok("a new run is seen", m); ok("brought, waits for the exam", g.bring(m) and g.state["state"] == "exam" and gym.library.startswith("bm25_deep-") and loads == [gym.library]); ok("no decision before both exams", g.decide() is None); lib = gym.library
    row(lib, "offline", .40); ok("... still one missing", g.decide() is None); row(lib, "online", .42); ok("24 more right: kept", g.decide() is True and g.state["state"] == "kept", g.state["result"]); ok("the collector knows its articles", G.titles(d)[0] == {"mars", "little house"})
    # a worse one
    time.sleep(1); cloud["files"] = "bm25_deep/info.json 1KB 2027-01-31 02:00"; import unittest.mock as um
    with um.patch.object(G.time, "strftime", lambda f, *a: "299901010000" if f == "%Y%m%d%H%M" else time.asctime()): g.bring(g.look())
    new = gym.library; ok("the old one rests during the exam", new != lib and G.active(d).name == new and (d / lib / "OFF").exists()); row(new, "offline", .405); row(new, "online", .42); ok("only 2 more right: switched off, the old one is back", g.decide() is False and G.active(d).name == lib and gym.library == lib and (d / new / "OFF").exists(), g.state["result"])
    ok("more right but many more sure mistakes: no", G.compare({"n": 400, "right": .3, "confidently_wrong": .1}, {"n": 400, "right": .4, "confidently_wrong": .15})[0] is False); print(G.compare({"n": 4, "right": .5, "confidently_wrong": 0, "marks": "1100"}, {"n": 4, "right": .75, "confidently_wrong": 0, "marks": "0111"}))
    # tasks that the big library already solves go straight back to the examiner
    from gramlab.system import project as P
    with b._c() as c: c.execute("insert into tasks(kind, subject, detail, by_tool, weight, created) values('read','Mars',?,'examiner',1,?)", (json.dumps([{"question": "how many moons", "answer": ["2"]}]), time.time() - 9999))
    pr = P.Project(d, "asked-for"); pr.state.update(mode="list", board=True); pr.fetch = lambda u: (_ for _ in ()).throw(AssertionError("must not fetch")); pr.build = lambda: None; pr.step_list(); s = b.status(); ok("asked again without a download", s["tasks"].get("ask again") == {"open": 1} and s["last"][0]["result"] == "stored: Mars", s["last"][0])
    # the picker from Kaggle: fetched, the former one kept, and back again
    import zipfile
    from gramlab.system import rerank
    w = Path(tempfile.mkdtemp()); now = rerank.folder(w); now.mkdir(parents=True); (now / "metrics.json").write_text('{"mrr_gain": 1}'); (now / "model.int8.onnx").write_text("old")
    def cli(*a):
        with zipfile.ZipFile(Path(a[-1]) / rerank.FILE, "w") as z: z.writestr("metrics.json", json.dumps({"clearly_better": True, "teacher": "t", "questions": 30000})); z.writestr("tokenizer.json", "{}"); z.writestr("model.int8.onnx", "new")
        return 0, "ok"
    m = rerank.fetch(w, run=cli); ok("the new picker is in place, the former one is kept", (now / "model.int8.onnx").read_text() == "new" and (w / "models" / "reranker-old" / "model.int8.onnx").read_text() == "old"); ok("the exam knows it", rerank.label(type("P", (), {"metrics": m})()) == "taught picker 30k")
    rerank.back(w); ok("and back", (now / "model.int8.onnx").read_text() == "old" and "teacher" not in (now / "metrics.json").read_text())
    try: rerank.fetch(w, run=lambda *a: (1, "403")); ok("a refusal is told", False)
    except ValueError as e: ok("a refusal is told", "403" in str(e) and (now / "model.int8.onnx").read_text() == "old")
    print("ALL OK" if not bad else f"{bad} BAD"); return bad


if __name__ == "__main__": sys.exit(main())
