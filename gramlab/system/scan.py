"""Scan loop: a fixed query set → scored run → change rules → run again.

    python -m gramlab.system.scan            # against the local data dir (GRAMLAB_DATA / ~/gramlab-data)
    POST /api/scan                           # the same from the running app; returns the scorecard as JSON

Each query carries checkable expectations, never prose:
    title        the article the passage route must read (substring, case-insensitive)
    facts        statements synthesis must produce: "relation:object substring" (object compared canonically)
    forbid       object substrings that must NOT appear anywhere in the synthesis (namesakes, tagger junk)
    support      minimum number of sources behind the first expected fact
Scores per query: article (0/1), fact recall (found/expected), junk (count of forbidden hits), support ok (0/1),
seconds. The scorecard is printed and appended to results/scan_log.jsonl with a timestamp and the git revision,
so two runs can be compared line by line. A rule change is accepted when no untargeted query gets worse.
"""
from __future__ import annotations

import json
import os
import subprocess
import time

QUERIES = [
    {"q": "who is Churchill", "title": "winston churchill", "facts": ["is_a:statesman"], "forbid": ["band", "film", "software"]},
    {"q": "what is gravity", "title": "gravity", "facts": [], "forbid": ["software", "album", "song"]},
    {"q": "population of Tokyo", "title": "tokyo", "facts": ["number:population"], "forbid": ["novel"]},
    {"q": "capital of Australia", "title": "australia", "facts": [], "forbid": []},
    {"q": "what is metformin used for", "title": "metformin", "facts": ["treats:type 2 diabetes", "class:biguanide"], "forbid": ["united states", "goal"], "support": 2},
    {"q": "side effects of metformin", "title": "metformin", "facts": ["causes:nausea", "causes:diarrhea", "causes:lactic acidosis"], "forbid": ["film", "album", "book"]},
    {"q": "how does metformin work", "title": "metformin", "facts": ["mechanism:glucose"], "forbid": []},
    {"q": "what did Marie Curie discover", "title": "marie curie", "facts": ["record:discover:polonium", "record:discover:radium"], "forbid": ["charity"]},
    {"q": "tell me about Abraham Lincoln", "title": "abraham lincoln", "facts": ["role:president", "record:lead:union"], "forbid": ["united states →", "states lead"]},
    {"q": "who is Kennedy", "title": "john f. kennedy", "facts": ["is_a:politician"], "forbid": ["film", "roberts"]},
    {"q": "what is christmas", "title": "christmas", "facts": ["is_a:holiday"], "forbid": ["song", "album"]},
    {"q": "how far from Paris to London", "title": "", "facts": [], "forbid": ["new mexico"]},
]


def _rev():
    fixed = os.path.join(os.path.dirname(__file__), "..", "..", "VERSION")          # a portable copy has no git
    if os.path.exists(fixed):
        with open(fixed, encoding="utf-8") as f:
            return f.read().strip()
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=os.path.dirname(__file__)).stdout.strip()
    except Exception:
        return ""


# Finance set: answers must come from the collector's modules (company-fundamentals, economic-series, company-events,
# financial-history). "answer" = a string that must appear in the passage answer; "latest" = the answer must carry the
# latest fiscal year present; "chart" = series.collect must return ≥ n dated numbers for the subject/metric.
QUERIES_FINANCE = [
    {"q": "revenue of nvidia corp", "title": "nvidia corp", "answer": "130,497,000,000", "chart": ["NVIDIA CORP", "revenue", 5]},
    {"q": "net income of apple inc", "title": "apple inc", "answer": "USD", "chart": ["APPLE INC", "net income", 5]},
    {"q": "how much debt does nvidia corp have", "title": "nvidia corp", "answer": "debt"},
    {"q": "nvidia corp vs advanced micro devices inc revenue", "title": "", "chart": ["NVIDIA CORP, ADVANCED MICRO DEVICES INC", "revenue", 10]},
    {"q": "effective federal funds rate", "title": "effective federal funds rate", "chart": ["Effective federal funds rate", "", 10]},
    {"q": "us cpi inflation in 2022", "title": "", "answer": "%"},
    {"q": "what happened in the 2008 financial crisis", "title": "", "answer": "2008"},
    {"q": "who is the ceo of nvidia corp", "title": "nvidia corp", "answer": "Huang"},
    {"q": "gdp of afghanistan", "title": "afghanistan", "answer": "dollars"},
    {"q": "inflation in afghanistan", "title": "afghanistan", "answer": "percent"},
    {"q": "what is a biguanide", "title": "", "answer": ""},
    {"q": "side effects of atorvastatin", "title": "atorvastatin", "answer": ""},
]


def score_finance(chat, item):
    """Passage answer + chart data check for a finance item."""
    from ..retrieval import clean_title, section_base
    t0 = time.time()
    a = chat.ask(item["q"], mode="passage", writer=False, evidence=True)
    row = {"q": item["q"], "title": a.title, "seconds": round(time.time() - t0, 2), "why": a.why}
    if item.get("title"):
        row["article"] = int(section_base(clean_title(str(a.title))).lower() == item["title"])
    if item.get("answer") is not None:
        row["answer_ok"] = int(item["answer"].lower() in (a.text or "").lower()) if item["answer"] else int(a.kind != "none")
    if item.get("chart"):
        from . import series
        subj, metric, n = item["chart"]
        rows = series.collect(chat, [x for x in subj.split(",")], metric)
        row["chart_points"] = len(rows); row["chart_ok"] = int(len(rows) >= n)
    row["stage"] = "ok" if all(v != 0 for k, v in row.items() if k in ("article", "answer_ok", "chart_ok")) else ("data" if row.get("article") == 0 and chat._title.get(item.get("title", "")) is None else "rules")
    return row


def run_finance(chat, log_path=None):
    rows = [score_finance(chat, it) for it in QUERIES_FINANCE]
    card = {"when": time.strftime("%Y-%m-%d %H:%M"), "set": "finance", "rows": rows,
            "article_right": round(sum(r.get("article", 1) for r in rows) / len(rows), 2),
            "answer_right": round(sum(r.get("answer_ok", 1) for r in rows) / len(rows), 2),
            "chart_ok": round(sum(r.get("chart_ok", 1) for r in rows) / len(rows), 2),
            "seconds": round(sum(r["seconds"] for r in rows), 1)}
    if log_path:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(card, ensure_ascii=False) + "\n")
    return card


def fmt_finance(card):
    out = [f"finance scan {card['when']}: article-right {card['article_right']}, answer-right {card['answer_right']}, chart-data {card['chart_ok']} ({card['seconds']} s)"]
    for r in card["rows"]:
        flags = " ".join(f"{k}={v}" for k, v in r.items() if k in ("article", "answer_ok", "chart_ok", "chart_points"))
        out.append(f"  [{r['stage']:5}] {r['q']!r:48} → {str(r['title'])[:40]!r:42} {flags}")
    return "\n".join(out)


def score_one(chat, item, synth=True):
    from .facts import canon
    q = item["q"]
    t0 = time.time()
    a = chat.ask(q, mode="passage", writer=False, evidence=True)
    t_pass = time.time() - t0
    from ..retrieval import clean_title
    title_ok = int(clean_title(str(a.title)).lower() == item["title"]) if item.get("title") else None
    in_index = (chat._title.get(item["title"]) is not None) if item.get("title") else None
    row = {"q": q, "title": a.title, "article": title_ok, "in_index": in_index, "why": a.why, "seconds": round(t_pass, 2),
           "stage": ("data" if in_index is False else ("rules" if title_ok == 0 else "ok")) if title_ok is not None else "ok"}
    if synth:
        t1 = time.time()
        s = chat.ask(q, mode="synthesize", writer=False)
        row["synth_seconds"] = round(time.time() - t1, 2)
        text_l = s.text.lower()
        res = getattr(chat, "last_synthesis", None)
        found, missing = [], []
        for spec in item.get("facts", []):
            parts = spec.split(":")
            ok = False
            if parts[0] == "record" and res is not None:
                verb, obj = parts[1], parts[2]
                ok = any(st.action == verb and obj in st.obj for st in res["agreed"] + res["single"])
            elif res is not None:
                rel, obj = parts[0], ":".join(parts[1:])
                ok = any(g.relation == rel and canon(obj) in g.obj for g in res.get("facts", []))
            (found if ok else missing).append(spec)
        junk = [f for f in item.get("forbid", []) if f in text_l]
        row.update({"facts_found": found, "facts_missing": missing, "recall": round(len(found) / max(1, len(item.get("facts", []))), 2) if item.get("facts") else None,
                    "junk": junk, "support_ok": None})
        if item.get("support") and res is not None and item.get("facts"):
            spec = item["facts"][0]; rel, obj = spec.split(":")[0], ":".join(spec.split(":")[1:])
            best = max((g.support for g in res.get("facts", []) if g.relation == rel and canon(obj) in g.obj), default=0)
            row["support_ok"] = int(best >= item["support"]); row["support"] = best
        row["articles"] = res["articles"][:6] if res is not None else []
    return row


def run(chat, queries=None, synth=True, log_path=None):
    rows = [score_one(chat, it, synth) for it in (queries or QUERIES)]
    n_art = [r["article"] for r in rows if r["article"] is not None]
    rec = [r["recall"] for r in rows if r.get("recall") is not None]
    card = {"when": time.strftime("%Y-%m-%d %H:%M"), "rev": _rev(), "n": len(rows), "data_gaps": [r["q"] for r in rows if r.get("stage") == "data"],
            "article_right": round(sum(n_art) / max(1, len(n_art)), 2), "fact_recall": round(sum(rec) / max(1, len(rec)), 2) if rec else None,
            "junk_total": sum(len(r.get("junk", [])) for r in rows), "seconds": round(sum(r["seconds"] + r.get("synth_seconds", 0) for r in rows), 1), "rows": rows}
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(card, ensure_ascii=False) + "\n")
    return card


def fmt(card):
    out = [f"scan {card['when']} rev {card['rev']}: article-right {card['article_right']}, fact recall {card['fact_recall']}, junk {card['junk_total']}, {card['seconds']}s; data gaps: {card['data_gaps']}"]
    for r in card["rows"]:
        flag = "✓" if r["article"] else ("·" if r["article"] is None else ("✗ DATA" if r.get("stage") == "data" else "✗"))
        line = f" {flag} {r['q']:<32} → {str(r['title'])[:34]:<34}"
        if r.get("recall") is not None:
            line += f" recall {r['recall']}"
        if r.get("facts_missing"):
            line += f" missing {r['facts_missing']}"
        if r.get("junk"):
            line += f" JUNK {r['junk']}"
        if r.get("support_ok") is not None:
            line += f" support {r.get('support')}{'' if r['support_ok'] else ' (low)'}"
        out.append(line)
    return "\n".join(out)


def main(argv=None):
    import argparse
    from .local import load, data_dir
    ap = argparse.ArgumentParser(); ap.add_argument("--no-synth", action="store_true"); ap.add_argument("--log", default=None)
    a = ap.parse_args(argv)
    chat, _ = load()
    card = run(chat, synth=not a.no_synth, log_path=a.log or os.path.join(str(data_dir()), "scan_log.jsonl"))
    print(fmt(card))


if __name__ == "__main__":
    main()
