"""One round of the teaching loop against a running app (or in-process with --local).

    python scripts/teacher_round.py batch.jsonl [--url http://127.0.0.1:8765] [--holdout]

batch.jsonl: one {"question", "type"?, "subject"?, "attribute"?, "expected_title"?} per line — the teacher's batch,
labels optional. The round: dedupe near-identical questions, send to /api/teach_batch, print what was read with low
confidence or disagreed with its label, what was learned (template added), what was rejected (label not verifiable),
then the held-out comprehension score (type + subject + attribute right) before/after, so a round that did not help
is visible. Writes rounds to <data>/user/teacher_rounds.jsonl via the app's feedback log.
"""
import argparse, json, re, sys, urllib.request
from pathlib import Path

HOLD = Path(__file__).resolve().parents[1] / "gramlab" / "system" / "data" / "question_holdout.jsonl"


def post(url, path, body):
    r = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))


def norm(q):
    return re.sub(r"[^a-z0-9 ]+", " ", q.lower()).split()


def dedupe(items):
    seen, out = [], []
    for it in items:
        toks = set(norm(it["question"]))
        if any(len(toks & s) / max(1, len(toks | s)) > 0.85 for s in seen):
            continue
        seen.append(toks); out.append(it)
    return out


def holdout_score(url):
    items = [json.loads(l) for l in open(HOLD, encoding="utf-8") if l.strip()]
    res = post(url, "/api/teach_batch", {"items": [{"question": i["question"]} for i in items]})["items"]
    ok = 0
    misses = []
    for i, r in zip(items, res):
        rd = r.get("read", {})
        good = rd.get("type") == i["type"] and (rd.get("subject") or "").lower() == i["subject"].lower() and (rd.get("attribute") or "") == i.get("attribute", "")
        ok += good
        if not good:
            misses.append((i["question"], f"{rd.get('type')}/{rd.get('subject')}/{rd.get('attribute')}", f"{i['type']}/{i['subject']}/{i.get('attribute','')}"))
    return ok / max(1, len(items)), misses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch", nargs="?")
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--holdout", action="store_true", help="only score the held-out set")
    a = ap.parse_args()
    before, misses = holdout_score(a.url)
    print(f"held-out comprehension before: {before:.2f}")
    if a.holdout or not a.batch:
        for q, got, want in misses:
            print(f"  miss  {q!r}: read {got}, want {want}")
        return
    items = [json.loads(l) for l in open(a.batch, encoding="utf-8") if l.strip()]
    items = dedupe(items)
    res = post(a.url, "/api/teach_batch", {"items": items})
    rows = res["items"]
    low = [r for r in rows if (r.get("read", {}).get("confidence") or 0) < 0.8]
    dis = [r for r in rows if r.get("agree") is False]
    learned = [r for r in rows if r.get("learned")]
    rej = [r for r in rows if r.get("rejected")]
    print(f"batch: {len(items)} after dedupe · low-confidence {len(low)} · disagreed with label {len(dis)} · learned {len(learned)} · rejected {len(rej)} · bank {res['bank']}")
    for r in dis[:40]:
        print(f"  {r['question']!r}: read {r['read'].get('type')}/{r['read'].get('subject')}/{r['read'].get('attribute')} → {'learned ' + r['learned'] if r.get('learned') else 'rejected: ' + r.get('rejected', '')}")
    for r in low[:20]:
        if r.get("agree") is None:
            print(f"  unsure {r['question']!r}: {r['read'].get('how')} → label it")
    after, _ = holdout_score(a.url)
    print(f"held-out comprehension after: {after:.2f} ({after - before:+.2f}); gain per 100 labels: {100 * (after - before) / max(1, len(learned)):+.1f}")


if __name__ == "__main__":
    main()
