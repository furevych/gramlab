"""The Predict room on made-up tables with known truth. Run: python tests/test_tabular.py"""
import base64, csv, io, pickle, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from gramlab.system import predroom as pr, tabular as tb

bad = 0
def ok(what, x, detail=""):
    global bad; bad += not x; print("ok  " if x else "BAD ", what, detail)
def text(T): f = io.StringIO(); w = csv.writer(f); w.writerow(T); w.writerows(zip(*T.values())); return f.getvalue()
S = lambda v: [("" if x is None or x != x else f"{x:.5g}") for x in v]


def main():
    g = np.random.default_rng(5); n = 1500; age, dose, z = g.uniform(20, 80, n), g.uniform(0, 10, n), g.normal(size=n); city = g.choice(["Kyiv", "Lviv", "Odesa"], n)
    y = np.where(age > 50, 3.0, .5) * dose + (city == "Lviv") * 6 + g.normal(size=n) * 2; T = {"id": [str(i + 1000) for i in range(n)], "age": S(age), "dose": S(dose), "z": S(z), "city": list(city), "y": S(y)}
    r, p, m = tb.learn(T, "y", folds=3); M = {q["method"]: q for q in r["methods"]}; best = 4 / y.var()
    ok("an effect that depends on a condition: close to the best possible", 1 - M["Mix of all"]["better_than_nothing"] < 1.25 * best, f"{1 - M['Mix of all']['better_than_nothing']:.4f}, best {best:.4f}")
    d = [q for q in r["depends"] if q["column"] == "dose" and q["depends_on"] == "age"]; ok("... and it is named", d, d and (d[0]["low"], d[0]["high"]))
    ok("the id is not used", all(i["column"] != "id" for i in r["important"])); ok("the empty column is not said to matter", next((i["share"] for i in r["important"] if i["column"] == "z"), 0) < .02)
    # nothing there
    wrong = 0
    for s in range(6):
        g = np.random.default_rng(s); N = {f"x{j}": S(g.normal(size=250)) for j in range(6)}; N["y"] = S(g.normal(size=250)) if s % 2 else list(g.choice(["a", "b"], 250)); wrong += tb.learn(N, "y", folds=3)[0]["methods"][-1]["range"][0] > 0
    ok("pure chance: nothing claimed", wrong == 0, f"{wrong} of 6")
    # traps
    y2 = (y > np.median(y)).astype(int); L = {**T, "y": ["yes" if v else "no" for v in y2], "result code": [str(3 * v + 1) if g.random() > .001 else "1" for v in y2]}; r, _, _ = tb.learn(L, "y", folds=3); ok("a column that gives the answer away", any("result code" == w.get("column") for w in r["warnings"]))
    del L["result code"]; Q = {k: v[:400] for k, v in L.items() if k != "y"}; Q["age"] = S(np.random.default_rng(1).uniform(70, 95, 400)); r, p, m = tb.learn(L, "y", test=Q, folds=3); ok("a file to predict that is different", any(w["what"].startswith("test file") for w in r["warnings"])); ok("yes is the answer that is counted", r["names"] == ["no", "yes"])
    a = tb.apply(pickle.loads(pickle.dumps(m)), Q); ok("the kept model gives the same predictions", np.allclose(a["chance of yes"], p["chance of yes"]))
    # words, dates, gaps, classes
    w = g.choice(["good quiet clean room", "dirty loud broken lift", "friendly staff great food", "rude staff cold food"], n); tail = [" ".join(g.choice(["the", "hotel", "stay", "night", "week", "city", "view"], 4)) for _ in range(n)]; day = [f"2025-{1 + i % 12:02d}-{1 + i % 28:02d}" for i in range(n)]
    c = [("bad" if ("dirty" in a or "rude" in a) else "fine" if int(b[5:7]) < 7 else "great") for a, b in zip(w, day)]; X = {"review": [f"{a} {b}" for a, b in zip(w, tail)], "day": day, "z": ["" if i % 3 else "1.5" for i in range(n)], "grade": c}; r, _, m = tb.learn(X, "grade", folds=3); k = {q["name"]: q["type"] for q in r["columns"]}
    ok("types", k["review"] == "text" and k["day"] == "date", k); ok("words and dates together", r["methods"][-1]["right"] > .97, r["methods"][-1]["right"]); tb.apply(pickle.loads(pickle.dumps(m)), {k: v[:5] for k, v in X.items()})
    # copies of one person must not help
    who = np.repeat(np.arange(120), 8); mark = np.random.default_rng(2).normal(size=(120, 5))[who]; G = {f"m{j}": S(mark[:, j]) for j in range(5)}; G["person"] = [f"p{i}" for i in who]; G["y"] = S(np.random.default_rng(3).normal(size=120)[who]); loose = tb.learn(G, "y", folds=3, leave=("person",))[0]["methods"][-1]["better_than_nothing"]; tight = tb.learn(G, "y", folds=3, group="person")[0]["methods"][-1]["range"][0]
    ok("rows of one person kept together: no false success", loose > .5 and tight <= 0, f"apart {loose:.2f}, together {tight:.2f}")
    t = np.arange(600); O = {"t": [str(i) for i in t], "x": S(np.sin(t / 9)), "y": S(np.sin(t / 9) * 3 + np.random.default_rng(4).normal(size=600))}; r = tb.learn(O, "y", order="t", folds=3)[0]; ok("later rows only", r["tested_on"].startswith("later") and r["methods"][-1]["better_than_nothing"] > .6, r["methods"][-1]["better_than_nothing"])
    # the room: files in, files out
    d = Path(tempfile.mkdtemp()); up = lambda n, T: pr.handle(d, {"action": "upload", "name": n, "data_b64": base64.b64encode(text(T).encode()).decode()}); H = {k: list(v) for k, v in T.items()}; truth = [H["y"][i] for i in range(0, 1500, 10)]
    for i in range(0, 1500, 10): H["y"][i] = ""
    u = up("shop.csv", H); ok("upload", u["rows"] == 1500 and {c["name"]: c["type"] for c in u["columns"]}["id"] == "id"); print(pr.handle(d, {"action": "start", "train": "shop.csv", "target": "y"}))
    while pr.JOB["state"] == "running": time.sleep(.3)
    ok("run", pr.JOB["state"] == "done", pr.JOB["message"]); R = pr.handle(d, {"action": "list"})["runs"]; F = pr.handle(d, {"action": "predictions", "name": R[0]["name"]}); rows = list(csv.DictReader(io.StringIO(F["text"]))); e = np.array([float(a["y"]) - float(b) for a, b in zip(rows, truth)]); inside = np.mean([float(a["low (80%)"]) <= float(b) <= float(a["high (80%)"]) for a, b in zip(rows, truth)])
    ok("rows without an answer are predicted, in order", len(rows) == 150 and [r["id"] for r in rows] == [str(1000 + i) for i in range(0, 1500, 10)] and e.std() < 2.6, round(e.std(), 2)); ok("about 80% inside the range", .68 < inside < .92, inside)
    N = pr.handle(d, {"action": "new", "name": R[0]["name"], "table": "shop.csv"}); ok("new cases", N["text"].count("\n") == 1501); ok("a clear message", "no column" in pr.handle(d, {"action": "start", "train": "shop.csv", "target": "zz"}).get("error", "")); ok("outside the folder", "error" in pr.handle(d, {"action": "columns", "table": "../../etc/passwd"}))
    up("sample.csv", {"id": [str(1000 + i) for i in range(1490, -1, -10)], "y": ["0"] * 150}); Z = list(csv.reader(io.StringIO(pr.handle(d, {"action": "submission", "name": R[0]["name"], "sample": "sample.csv"})["text"]))); ok("in the form of a competition", Z[0] == ["id", "y"] and Z[1][0] == "2490" and abs(float(Z[-1][1]) - float(rows[0]["y"])) < 1e-3 and len(Z) == 151, Z[:2])
    res = {"kind": "yes-no", "names": ["0", "1"], "target": "t"}; q = {"chance of 1": np.array([.2, .7]), "t": ["0", "1"]}; ok("a chance or a class, as the sample shows", tb.submission(res, ["5", "6"], q, {"id": ["6", "5"], "t": ["0.5", "0.5"]})["t"] == ["0.7", "0.2"] and tb.submission(res, ["5", "6"], q, {"id": ["6", "5"], "t": ["0", "0"]})["t"] == ["1", "0"])
    try: tb.read_table(b"a,b\n1,2\n1,2,3\n1\n3\n"); ok("broken file", False)
    except ValueError as x: ok("broken file", True, x)
    print("ALL OK" if not bad else f"{bad} BAD"); return bad


if __name__ == "__main__": sys.exit(main())
