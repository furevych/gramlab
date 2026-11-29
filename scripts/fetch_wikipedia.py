"""Fetch clean encyclopedic text from the Wikimedia Wikipedia dump on the Hugging Face hub.

  python scripts/fetch_wikipedia.py --lang simple --out data/simplewiki.jsonl              # all of Simple English Wikipedia
  python scripts/fetch_wikipedia.py --lang en --max_articles 120000 --out data/enwiki.jsonl  # first 120k English articles (streamed)

Writes one JSON object per article: {"title": ..., "text": ...}; `corpora.json` reads it as plain_text.
Filters out stubs, disambiguation pages and list pages. Needs internet and the `datasets` library.
"""
import argparse, json, re, sys, time


def clean(text: str) -> str:
    text = re.sub(r"\n==+[^=\n]+==+\n", "\n\n", text)          # section headers that survived
    text = re.sub(r"\[\d+\]", "", text)                        # citation markers
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


DOMAINS = {
    "medical": re.compile(r"\b(?:is|was|are) (?:an? |the )?(?:[\w\-,]+ ){0,6}?(?:medications?|medicines?|drugs?|pharmaceuticals?|antibiotics?|vaccines?|analgesics?|antidepressants?|antipsychotics?|anticoagulants?|steroids?|hormones?|enzymes?|neurotransmitters?|diseases?|disorders?|syndromes?|infections?|conditions?|illness(?:es)?|cancers?|tumou?rs?|carcinomas?|lymphomas?|leuk(?:a)?emias?|viruses?|bacteri(?:um|a)|pathogens?|parasites?|symptoms?|injur(?:y|ies)|fractures?|surger(?:y|ies)|procedures?|therap(?:y|ies)|treatments?|diagnos(?:is|tic)|vitamins?|nutrients?|organs?|glands?|bones?|muscles?|arteries|veins?|nerves?|tissues?|cells?|proteins?|genes?|receptors?|inhibitors?|agonists?|antagonists?|allerg(?:y|ies|ens?)|deficienc(?:y|ies)|poisoning|toxins?|anesthetics?|sedatives?|stimulants?|opioids?|supplements?)\b", re.I),
}


def in_domain(title: str, text: str, domain: str) -> bool:
    """The lead paragraph says what the thing is; the domain decides on that sentence, never on the body."""
    if not domain:
        return True
    rx = DOMAINS[domain]
    lead = next((p for p in text.split("\n") if len(p.split()) >= 20), text[:600])
    first = re.split(r"(?<=[.!?])\s+(?=[A-Z])", lead, maxsplit=2)[:2]
    return bool(rx.search(" ".join(first)[:400])) or bool(re.search(r"\((?:medication|drug|medicine|disease|disorder|syndrome|protein|gene|enzyme|anatomy|symptom)\)$", title))


def keep(title: str, text: str, min_words: int) -> bool:
    if title.startswith(("List of", "Lists of", "Index of", "Outline of", "Timeline of")):
        return False
    if "may refer to" in text[:300] or "disambiguation" in title.lower():
        return False
    return len(text.split()) >= min_words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="simple", help="simple | en | de | ...")
    ap.add_argument("--snapshot", default="20231101")
    ap.add_argument("--max_articles", type=int, default=0, help="0 = all")
    ap.add_argument("--skip", type=int, default=0, help="skip this many kept articles first (continue a previous fetch)")
    ap.add_argument("--lead_only", type=int, default=0, help="keep only the first paragraph, cut to this many words (index-only dumps)")
    ap.add_argument("--stream", action="store_true", help="stream even without --max_articles (no 20 GB cache)")
    ap.add_argument("--min_words", type=int, default=60)
    ap.add_argument("--fill_from", default="", help="second snapshot (e.g. 20220301) streamed after the first; adds titles the first lacks. "
                    "The 20231101 dump on the Hub is missing thousands of major articles (Roman Empire, Paris, Gravity ...).")
    ap.add_argument("--domain", default="", help="keep only articles whose lead says the thing is of this domain: medical")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from datasets import load_dataset
    name = f"{args.snapshot}.{args.lang}"
    stream = bool(args.max_articles or args.skip or args.stream or args.fill_from)
    print(f"[fetch] wikimedia/wikipedia {name} (streaming={stream}) ...", flush=True)
    ds = load_dataset("wikimedia/wikipedia", name, split="train", streaming=stream)
    t0 = time.time(); n = kept = words = skipped = 0
    seen_titles = set()

    def parquet_source(repo, prefix):
        """Stream a snapshot stored as parquet files in a Hub repo (the script-based 'wikipedia' dataset can no longer be
        loaded, but legacy-datasets/wikipedia keeps data/20220301.en/*.parquet)."""
        from huggingface_hub import list_repo_files
        files = [f for f in list_repo_files(repo, repo_type="dataset") if f.startswith(prefix) and f.endswith(".parquet")]
        if not files:
            raise FileNotFoundError(f"no parquet under {prefix} in {repo}")
        urls = [f"https://huggingface.co/datasets/{repo}/resolve/main/{f}" for f in sorted(files)]
        print(f"[fetch] {repo}: {len(urls)} parquet files under {prefix}", flush=True)
        return load_dataset("parquet", data_files=urls, split="train", streaming=True)

    def sources():
        yield ds
        if args.fill_from:
            fname = f"{args.fill_from}.{args.lang}"
            print(f"[fetch] filling gaps from {fname} ({kept:,} titles so far) ...", flush=True)
            attempts = [
                ("legacy-datasets/wikipedia (parquet)", lambda: parquet_source("legacy-datasets/wikipedia", f"data/{fname}/")),
                ("wikipedia (parquet)", lambda: parquet_source("wikipedia", f"data/{fname}/")),
                ("wikimedia/wikipedia", lambda: load_dataset("wikimedia/wikipedia", fname, split="train", streaming=True)),
                ("graelo/wikipedia 20230601", lambda: load_dataset("graelo/wikipedia", f"20230601.{args.lang}", split="train", streaming=True)),
            ]
            for label, make in attempts:
                try:
                    d2 = make(); it = iter(d2); first = next(it)                 # fail here, not mid-stream
                except Exception as e:
                    print(f"[fetch] {label}: {type(e).__name__}: {str(e)[:140]}", flush=True)
                    continue
                import itertools
                print(f"[fetch] filling from {label}", flush=True)
                yield itertools.chain([first], it)
                return
            print("[fetch] WARNING: no fill source could be opened", flush=True)

    def rows():
        for src in sources():
            for r in src:
                yield r

    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows():
            if args.fill_from:
                if r["title"] in seen_titles:
                    continue
                seen_titles.add(r["title"])
            n += 1
            text = clean(r["text"])
            if keep(r["title"], text, args.min_words) and in_domain(r["title"], text, args.domain):
                if skipped < args.skip:
                    skipped += 1
                    if skipped % 20000 == 0:
                        print(f"[fetch] skipped {skipped:,} / {args.skip:,} ({time.time()-t0:.0f}s)", flush=True)
                    continue
                if args.lead_only:
                    lead = next((p for p in text.split("\n") if len(p.split()) >= 20), "")
                    if not lead:
                        continue
                    text = " ".join(lead.split()[:args.lead_only])
                fh.write(json.dumps({"title": r["title"], "text": text}, ensure_ascii=False) + "\n")
                kept += 1; words += len(text.split())
            if kept and kept % 20000 == 0:
                print(f"[fetch] {kept:,} articles kept / {n:,} seen, {words/1e6:.1f}M words, {time.time()-t0:.0f}s", flush=True)
            if args.max_articles and kept >= args.max_articles:
                break
    print(f"[fetch] done: {kept:,} articles, {words/1e6:.1f}M words -> {args.out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
