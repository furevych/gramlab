"""Score the free-text summarizer against human summaries.

    python scripts/eval_summarizer.py [path/to/essays.jsonl]

Each line: {"id", "title", "text", "summary"} with a human-written one-paragraph summary. Prints ROUGE-1 / ROUGE-2 F1
and length for four systems: lead-3 (first three sentences), extract (chosen sentences), condensed, frames.
Add your own essays with your own summaries to the file — the frame rules are judged on them, not on the two seeds.
"""
import json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gramlab.system.summarizer import default_scorer, summarize_text, SENT  # noqa: E402


def grams(text, n):
    w = re.findall(r"[a-z0-9]+", text.lower())
    return [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]


def rouge(cand, ref, n):
    c, r = grams(cand, n), grams(ref, n)
    if not c or not r:
        return 0.0
    from collections import Counter
    cc, rc = Counter(c), Counter(r)
    overlap = sum(min(v, rc[k]) for k, v in cc.items())
    p, rec = overlap / len(c), overlap / len(r)
    return 0.0 if overlap == 0 else 2 * p * rec / (p + rec)


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "gramlab/system/data/essays/essays.jsonl"
    items = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    sc = default_scorer()
    systems = {"lead-3": [], "extract": [], "condensed": [], "frames": []}
    for it in items:
        text = it["text"]
        r = summarize_text(text, sc, k=4, title=it.get("title", ""))
        sents = r.get("sents") or [s for s in SENT.split(text) if s.strip()]
        outs = {"lead-3": " ".join(sents[:3]), "extract": r["abstract"], "condensed": r["condensed"]["abstract"], "frames": (r.get("frames") or {}).get("frame") or r["condensed"]["abstract"]}
        print(f"\n== {it['id']}")
        for name, out in outs.items():
            r1, r2 = rouge(out, it["summary"], 1), rouge(out, it["summary"], 2)
            systems[name].append((r1, r2, len(out.split())))
            print(f"  {name:10} R1 {r1:.3f}  R2 {r2:.3f}  {len(out.split()):3d} words")
        print("  frames:", outs["frames"][:300])
    print("\n== mean over", len(items))
    for name, rows in systems.items():
        print(f"  {name:10} R1 {sum(x[0] for x in rows)/len(rows):.3f}  R2 {sum(x[1] for x in rows)/len(rows):.3f}  {sum(x[2] for x in rows)/len(rows):.0f} words")


if __name__ == "__main__":
    main()
