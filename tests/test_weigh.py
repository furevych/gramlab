"""The judge of variables on made-up people where the truth is known, and the weighed choice of an answer."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gramlab.system import weigh as w, choose as c


def people(seed, later=False, n=1500):
    r = np.random.default_rng(seed); ill, g = r.normal(size=n), r.integers(0, 2, n); d = {"device": ill + r.normal(0, .6, n), "said": np.round(2 * ill + r.normal(0, 1.5, n)), "mood": np.round(3 * r.normal(size=n)), "turns": r.normal(size=n), "moves": .6 * ill + r.normal(size=n) + 1.5 * later}
    d["gone"] = np.full(n, np.nan) if later else .5 * ill + r.normal(size=n); d["holes"] = np.where((g == 1) & (r.random(n) < .5), np.nan, .5 * ill + r.normal(size=n)); y = (r.random(n) < 1 / (1 + np.exp(1 - 1.2 * ill - d["turns"] * (2 * g - 1)))).astype(float); d["result"] = y * 2 + r.normal(0, .5, n); d["pulse"] = r.normal(size=n)
    return list(d), np.column_stack(list(d.values())), y, g


def main():
    N, X, y, g = people(1); _, B, _, _ = people(2, True); told = {k: "instrument" for k in N} | {"said": "patient", "mood": "patient"}
    J = {z["name"]: z for z in w.judge(X, N, y, told, groups={"sex": g}, other=B, result_of=("result",), repeats=3)}
    assert J["result"]["verdict"] == J["gone"]["verdict"] == "leave out" and J["result"]["weight"] == 0
    assert J["device"]["proven"] and J["device"]["verdict"] == "use" and J["device"]["fair"] == 1
    assert J["said"]["objective"] > J["mood"]["objective"] + .15 and not J["mood"]["proven"]
    assert J["moves"]["fair"] < .7 and "other values" in J["moves"]["why"] and J["holes"]["fair"] < .8 and "missing" in J["holes"]["why"]
    G = w.Gaps(N, told).fit(X); assert [x.split(":")[0] for x in G.new] == ["said", "mood"] and G.transform(B).shape == (len(B), len(N) + 2)
    keep = [j for j, k in enumerate(N) if k != "result"]; M = w.Weighed([J[N[j]]["weight"] for j in keep]).fit(X[:, keep], y); p = M.predict(X[:, keep]); assert 0 < p.min() and p.max() < 1 and p[y == 1].mean() > p[y == 0].mean() + .05
    P = [("Canal", "It was opened in 1901 by Mara Lind."), ("Harbour", "The harbour master was Otto Berg."), ("Mara Lind", "Mara Lind opened the canal in 1901."), ("Bridge", "Mara Lind also built a bridge.")]
    def span(i, a): t = f"{P[i][0]}. {P[i][1]}"; k = t.rindex(a); return k, k + len(a)
    R = [(4.0, *span(0, "Mara Lind")), (4.6, *span(1, "Otto Berg")), (4.0, *span(2, "Mara Lind")), (1.0, *span(3, "Mara Lind"))]; z = c.scores("Who opened the canal?", P, R, [3, 3, 3, 1], 1.5); assert z.argmax() in (0, 2), z          # two articles agree
    print("judge and choice: ok")


if __name__ == "__main__": main()
