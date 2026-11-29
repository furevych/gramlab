"""Which 100 (or 200, 300) words represent an article? Position (the lead) vs content.

    python scripts/select_passages.py --inp data/sample.jsonl --out data/sel200.jsonl --mode select --budget 200
    python scripts/select_passages.py --inp data/sample.jsonl --out data/lead100.jsonl --mode lead --budget 100

mode lead     the first paragraph cut to the budget (what the general index does today)
mode select   the first sentence (the definition) always, then sentences by score until the budget:
                score = Σ idf(term) over the sentence's content terms  (rare, specific words)
                      + 1.5 per number or year                          (facts carry numbers)
                      + 2.0 if the sentence names the article's subject (title words)
                      − 0.5 × its word count / 10                       (favour dense sentences)
                      − 4.0 × max Jaccard overlap with sentences already chosen (no repeats)
              idf comes from a first pass over the same file (document frequency of terms across articles).
Chosen sentences are written in their original order so the passage still reads as prose.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time

TOK = re.compile(r"[a-z0-9][a-z0-9'\-]*")
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
NUM = re.compile(r"\b\d[\d,.]*\b")
STOP = set("the a an and or of in on at to for with by from as is was are were be been being it its this that these those he she they his her their which who whom whose what when where why how not no also than then there here into over under between after before during about such more most other some any each all both many much very can could may might will would should has have had do does did but if while so".split())


def toks(s):
    return [t for t in TOK.findall(s.lower()) if t not in STOP and len(t) > 1]


def sentences(text):
    out = []
    for para in text.split("\n"):
        para = para.strip()
        if len(para.split()) < 4:
            continue
        out += [s.strip() for s in SENT.split(para) if len(s.split()) >= 4]
    return out


def df_pass(path, log=print):
    df, n, t0 = {}, 0, time.time()
    for line in open(path, encoding="utf-8"):
        r = json.loads(line); n += 1
        for t in set(toks(r["text"][:20000])):
            df[t] = df.get(t, 0) + 1
        if n % 50000 == 0:
            log(f"[select] df pass {n:,} articles, {len(df):,} terms, {time.time()-t0:.0f}s")
    return df, n


def select(text, title, budget, idf, n_docs):
    sents = sentences(text)
    if not sents:
        return text[:budget * 7]
    title_t = set(toks(title))
    chosen = [0]
    chosen_t = [set(toks(sents[0]))]
    used = len(sents[0].split())
    scores = []
    for i, s in enumerate(sents[1:], 1):
        ts = toks(s)
        if not ts:
            continue
        st = set(ts)
        sc = sum(idf.get(t, math.log(n_docs)) for t in st)
        sc += 1.5 * len(NUM.findall(s))
        sc += 2.0 if (st & title_t) else 0.0
        sc -= 0.5 * len(s.split()) / 10.0
        scores.append((sc, i, st, len(s.split())))
    scores.sort(key=lambda x: -x[0])
    for sc, i, st, w in scores:
        if used + w > budget:
            continue
        red = max((len(st & c) / max(1, len(st | c)) for c in chosen_t), default=0.0)
        if sc - 4.0 * red <= 0:
            continue
        chosen.append(i); chosen_t.append(st); used += w
        if used >= budget - 8:
            break
    return " ".join(sents[i] for i in sorted(chosen))


def lead(text, budget):
    para = next((p for p in text.split("\n") if len(p.split()) >= 20), text)
    words = para.split()
    return " ".join(words[:budget])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["lead", "select"], default="select"); ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--title_prefix", action="store_true", help="prepend the title to the passage text (context for the retriever)")
    a = ap.parse_args()
    idf, n = {}, 1
    if a.mode == "select":
        df, n = df_pass(a.inp)
        idf = {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}
    t0 = time.time(); k = 0; words = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for line in open(a.inp, encoding="utf-8"):
            r = json.loads(line)
            text = select(r["text"], r["title"], a.budget, idf, n) if a.mode == "select" else lead(r["text"], a.budget)
            if a.title_prefix:
                text = f"{r['title']}. {text}"
            fo.write(json.dumps({"title": r["title"], "text": text}, ensure_ascii=False) + "\n")
            k += 1; words += len(text.split())
            if k % 50000 == 0:
                print(f"[select] {a.mode}@{a.budget}: {k:,} articles, {words/k:.0f} words avg, {time.time()-t0:.0f}s", flush=True)
    print(f"[select] done {a.mode}@{a.budget}: {k:,} articles, {words/max(1,k):.0f} words avg -> {a.out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
