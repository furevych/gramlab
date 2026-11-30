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
    "chemfood": re.compile(r"\b(?:is|was|are) (?:an? |the )?(?:[\w\-,]+ ){0,6}?(?:chemical elements?|elements?|chemical compounds?|compounds?|molecules?|ions?|alkaloids?|acids?|salts?|esters?|alcohols?|polymers?|minerals?|metals?|gas(?:es)?|isotopes?|reagents?|solvents?|catalysts?|reactions?|oxides?|hydrocarbons?|amino acids?|fatty acids?|carbohydrates?|sugars?|lipids?|steroids?|peptides?|nutrients?|vitamins?|dietary minerals?|foods?|foodstuffs?|fruits?|vegetables?|dish(?:es)?|beverages?|drinks?|spices?|herbs?|grains?|cereals?|legumes?|nuts?|seeds?|dairy products?|meats?|fish(?:es)?|oils?|diets?|cuisines?)\b", re.I),
    "finance": re.compile(r"^(?:In (?:economics|finance|accounting|banking|macroeconomics|microeconomics|business|investing|taxation)\b)|\b(?:is|was|are) (?:an? |the )?(?:[\w\-,]+ ){0,6}?(?:compan(?:y|ies)|corporations?|banks?|insurers?|investment (?:firms?|banks?)|hedge funds?|asset managers?|stock exchanges?|exchanges?|currenc(?:y|ies)|cryptocurrenc(?:y|ies)|stock market index(?:es)?|indices|financial (?:instruments?|institutions?|markets?|crises|crisis|services?)|securit(?:y|ies)|bonds?|derivatives?|loans?|mortgages?|tax(?:es)?|tariffs?|subsid(?:y|ies)|economic (?:theor(?:y|ies)|concepts?|indicators?|polic(?:y|ies)|crises|crisis)|recessions?|depressions?|inflation|monetary polic(?:y|ies)|fiscal polic(?:y|ies)|central banks?|regulators?|accounting (?:standards?|principles?)|pension funds?|conglomerates?|retailers?|manufacturers?|airlines?|automakers?|brokerages?)\b", re.I),
    "it": re.compile(r"^(?:In (?:computer science|computing|mathematics|statistics|machine learning|information theory|software engineering|cryptography|computational complexity theory)\b)|\b(?:is|was|are) (?:an? |the )?(?:[\w\-,]+ ){0,6}?(?:programming languages?|scripting languages?|markup languages?|query languages?|algorithms?|data structures?|protocols?|software|operating systems?|libraries|library|frameworks?|compilers?|interpreters?|databases?|database management systems?|file formats?|computer (?:architectures?|networks?|viruses|programs?)|web browsers?|search engines?|machine learning (?:models?|methods?|algorithms?|techniques?)|neural networks?|statistical (?:methods?|tests?|models?)|cryptographic (?:hash functions?|algorithms?|protocols?)|encryption (?:standards?|algorithms?)|network protocols?|standards?|specifications?|APIs?|microprocessors?|processors?|instruction set architectures?|version control systems?|cloud computing (?:platforms?|services?)|distributed (?:systems?|databases?)|integrated development environments?|text editors?|package managers?|build (?:systems?|tools?))\b", re.I),
    "medical": re.compile(r"\b(?:is|was|are) (?:an? |the )?(?:[\w\-,]+ ){0,6}?(?:medications?|medicines?|drugs?|pharmaceuticals?|antibiotics?|vaccines?|analgesics?|antidepressants?|antipsychotics?|anticoagulants?|steroids?|hormones?|enzymes?|neurotransmitters?|diseases?|disorders?|syndromes?|infections?|conditions?|illness(?:es)?|cancers?|tumou?rs?|carcinomas?|lymphomas?|leuk(?:a)?emias?|viruses?|bacteri(?:um|a)|pathogens?|parasites?|symptoms?|injur(?:y|ies)|fractures?|surger(?:y|ies)|procedures?|therap(?:y|ies)|treatments?|diagnos(?:is|tic)|vitamins?|nutrients?|organs?|glands?|bones?|muscles?|arteries|veins?|nerves?|tissues?|cells?|proteins?|genes?|receptors?|inhibitors?|agonists?|antagonists?|allerg(?:y|ies|ens?)|deficienc(?:y|ies)|poisoning|toxins?|anesthetics?|sedatives?|stimulants?|opioids?|supplements?)\b", re.I),
}


TITLE_HINT = {"medical": r"\((?:medication|drug|medicine|disease|disorder|syndrome|protein|gene|enzyme|anatomy|symptom)\)$",
              "chemfood": r"\((?:chemistry|chemical|element|compound|food|fruit|dish|drink)\)$",
              "finance": r"\((?:company|bank|economics|finance|currency|business)\)$",
              "it": r"\((?:software|programming language|computing|computer science|protocol|algorithm|file format|database)\)$"}


def domains_of(title: str, text: str, domains) -> list:
    """Which of the requested domains the article belongs to; the lead's first two sentences decide, never the body."""
    if not domains:
        return [""]
    lead = next((p for p in text.split("\n") if len(p.split()) >= 20), text[:600])
    first = " ".join(re.split(r"(?<=[.!?])\s+(?=[A-Z])", lead, maxsplit=2)[:2])[:400]
    out = []
    for d in domains:
        if DOMAINS[d].search(first) or re.search(TITLE_HINT.get(d, r"$^"), title):
            out.append(d)
    return out


def in_domain(title: str, text: str, domain: str) -> bool:
    return bool(domains_of(title, text, [domain] if domain else []))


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
    ap.add_argument("--domain", default="", help="keep only articles whose lead says the thing is of this domain: medical | chemfood | finance | it; "
                                                "a comma list writes one file per domain: --out data/wiki.jsonl -> data/wiki.medical.jsonl ...")
    ap.add_argument("--keep_titles", default="", help="file with one title per line that is always kept (not counted against --max_articles)")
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

    must = set()
    if args.keep_titles:
        must = {l.strip().replace("_", " ") for l in open(args.keep_titles, encoding="utf-8") if l.strip()}
        print(f"[fetch] {len(must):,} titles always kept")
    domains = [d for d in args.domain.split(",") if d]
    outs = {}
    if len(domains) > 1:
        base = args.out[:-6] if args.out.endswith(".jsonl") else args.out
        outs = {d: open(f"{base}.{d}.jsonl", "w", encoding="utf-8") for d in domains}
        per = {d: 0 for d in domains}
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows():
            if args.fill_from:
                if r["title"] in seen_titles:
                    continue
                seen_titles.add(r["title"])
            n += 1
            text = clean(r["text"])
            forced = r["title"] in must
            over = bool(args.max_articles) and kept >= args.max_articles
            hits = (domains_of(r["title"], text, domains) if keep(r["title"], text, args.min_words) else []) if (forced or not over) else []
            if forced and not hits:
                hits = [""]
            if hits:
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
                line = json.dumps({"title": r["title"], "text": text}, ensure_ascii=False) + "\n"
                fh.write(line)
                for d in hits:
                    if d in outs:
                        outs[d].write(line); per[d] += 1
                kept += 1; words += len(text.split())
            if kept and kept % 20000 == 0 and hits:
                print(f"[fetch] {kept:,} articles kept / {n:,} seen, {words/1e6:.1f}M words, {time.time()-t0:.0f}s", flush=True)
            elif n % 500000 == 0:
                print(f"[fetch] scanning: {n:,} seen, {kept:,} kept, {len(must)} must-keep titles still to find, {time.time()-t0:.0f}s", flush=True)
            if args.max_articles and kept >= args.max_articles and not must:
                break
            if must and forced:
                must.discard(r["title"])
                if not must and args.max_articles and kept >= args.max_articles:
                    break
    for d, f in outs.items():
        f.close(); print(f"[fetch] {d}: {per[d]:,} articles -> {f.name}")
    print(f"[fetch] done: {kept:,} articles, {words/1e6:.1f}M words -> {args.out} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
