"""The engine that is in gramlab now (gramlab/system/relate.py), spoken in the lab's words. The one to beat."""
from gramlab.system import relate

CARD = {"name": "relations", "does": "Finds each link in one group of people, tests it in the other, and corrects it for everything that comes earlier.", "made_by": "gramlab",
        "limits": "Looks at one factor at a time, so it cannot see pairs that matter only together; does not look at who is missing."}
SAY = {"holds": "real", "curve": "curve", "turns around": "opposite", "redirected": "through", "explained": "not real", "explained by age and sex": "not real", "no link": "not real", "runs the other way": "cannot tell"}


def run(t):
    T = relate.Table(t.values, {k: {**i, "words": k} for k, i in t.info.items()}, t.weight, t.stratum, t.cluster, t.round); out = []
    for r in relate.Relations(T, t.outcome).scan()["relations"]:
        v = SAY.get(r["verdict"], "unsure"); g = (r.get("groups") or [None])[0]
        out.append({"factor": r["factor"], "verdict": v, "way": "higher" if (r.get("after_all") or 0) > 0 else "lower", "why": r.get("why") or r["verdict"], "effect": r.get("after_all"), "range": r.get("range"), "because": [a for a, _ in r.get("explained_by", [])], "score": r.get("score"), **({"group": {g["by"]: {k: v for k, v in g.items() if k not in ("by", "opposite")}}} if g else {})})
    return out
