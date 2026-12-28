"""Saved patterns, and which of them can apply to one case.

A pattern is what remains of a search after the people are gone: only statistics, a few hundred bytes, safe to share.
    {"id", "outcome", "factor", "verdict", "way", "effect", "per", "unit", "range", "turns_at", "groups", "score", "why", "table", "people", "when", "limits": {column: [low, high]}}
"""
import hashlib, json
from pathlib import Path

USABLE = ("holds", "curve", "turns around", "real", "opposite")


def from_scan(result, limits=None):
    """The answer of gramlab's Relations search -> patterns (also the rejected ones: knowing what did NOT hold saves work)."""
    out = []
    for r in result["relations"]:
        if r["verdict"] == "too little data":
            continue
        p = {"outcome": result["outcome"], "factor": r["factor"], "verdict": r["verdict"], "way": "higher" if (r.get("after_all") or 0) > 0 else "lower", "effect": r.get("after_all"), "per": r.get("per"), "unit": result.get("unit"), "range": r.get("range"), "turns_at": r.get("turns_at"), "groups": r.get("groups") or [], "explained_by": r.get("explained_by") or [], "score": r.get("score"), "why": r.get("why"), "table": result.get("table", ""), "people": r.get("people"), "when": result.get("when"), "limits": limits or {}}
        p["id"] = hashlib.sha1(f"{p['table']}|{p['outcome']}|{p['factor']}".encode()).hexdigest()[:10]; out.append(p)
    return out


def save(path, patterns):
    """Newer replaces older for the same table, outcome and factor."""
    p = Path(path); have = {x["id"]: x for x in load(p)}; have.update({x["id"]: x for x in patterns}); p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in have.values()) + "\n", encoding="utf-8"); return len(have)


def load(path):
    p = Path(path); return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def applies(p, case):
    """("yes" | "no" | "unknown", reason) for one pattern and one case {column: value}."""
    if p["verdict"] not in USABLE:
        return "no", f"not a usable pattern: {p['verdict']}"
    if case.get(p["factor"]) is None:
        return "unknown", f"{p['factor']} is not known for this case"
    for k, (lo, hi) in (p.get("limits") or {}).items():
        if case.get(k) is not None and not lo <= case[k] <= hi:
            return "no", f"{k} = {case[k]} is outside the people studied ({lo} to {hi})"
    return "yes", p.get("why") or "inside the people studied"


def for_case(patterns, outcome, case):
    rows = [(p, *applies(p, case)) for p in patterns if p["outcome"] == outcome]; order = {"yes": 0, "unknown": 1, "no": 2}
    return sorted(rows, key=lambda r: (order[r[1]], -(r[0].get("score") or 0)))
