# Data collection spec — what an external module must look like

Hand this file (or the "Prompt" section at the end) to whoever or whatever collects the data — a person, GPT, a
script. The program accepts only what passes `scripts/validate_module.py`; everything else is rejected with a
reason, so the collector can fix it rather than the index quietly absorbing noise.

## 1. The unit: one record = one source document, in its own words
```json
{"title": "Metformin",
 "text": "Metformin is a biguanide antihyperglycemic agent. Metformin is the first-line medication for type 2 diabetes. Metformin reduces hepatic glucose production and increases insulin sensitivity. Metformin may rarely cause lactic acidosis. The elimination half-life of metformin is approximately 6.2 hours. The usual adult dose is 500 to 2550 mg per day.",
 "source": "https://www.ncbi.nlm.nih.gov/books/NBK518983/",
 "publisher": "StatPearls / NCBI Bookshelf",
 "date": "2024-02-29",
 "type": "review",
 "domain": "medical",
 "tier": 1,
 "license": "CC BY-NC-ND 4.0",
 "language": "en"}
```
One line per record in a `.jsonl` file; a module folder holds the files and a `module.json` (see docs/MODULES.md).

## 2. Source rules (what counts as highest quality)
- **Primary or authoritative only**: regulator pages (FDA, EMA, SEC, central banks), peer-reviewed papers and
  reviews (PubMed/NCBI, arXiv for cs/stat), official statistics (FRED, World Bank, USDA FoodData), standards and
  RFCs, company filings (10-K, annual reports), established references (textbooks, Merck Manual, StatPearls).
  Encyclopaedias are tier 2; news, blogs, forums, marketing pages, AI-generated text are tier 3 and are **not**
  accepted into a tier-1 module.
- **Every record names its source** with a resolvable URL (or DOI/ISBN), the publisher, and the publication or
  last-reviewed date. No URL → rejected.
- **Licence stated**: public domain, CC BY, CC BY-SA, CC BY-NC-ND, "terms of use permit research copying", or
  "own notes". Unknown → rejected.
- **No mixing**: one record = one source. A record that merges several pages cannot be traced; split it.
- **No invention**: nothing that is not in the source. If the source hedges ("may", "in rare cases"), keep the
  hedge; if it gives a number, keep the number, its unit and its date.

## 3. Text rules (how the sentences must be written so the program reads them)
The extractor reads sentences of the shape *Subject — verb — object*. Write for it:
1. **Name the subject in every sentence.** "Metformin reduces…", not "It reduces…"; "Nvidia reported…", not
   "The company reported…". Pronouns are allowed only inside one sentence.
2. **One fact per sentence**, declarative, present or simple past. No rhetorical questions, no bullet fragments,
   no headings inside `text`; lists become "X includes A, B and C."
3. **Numbers carry unit and date**: "revenue was US$26.97 billion in fiscal 2023", "half-life is 6.2 hours",
   "population was 8,336,817 in 2022". A number without a unit or a year is dropped by the validator.
4. **Relations in plain verbs**: *is a / belongs to the class / is used to treat / works by …ing / may cause /
   should not be used in / is sold as / founded / acquired / depends on / regulates / inhibits / is found in /
   contains / is rich in / competes with / is required for*. These are the verbs the fact reader knows; synonyms are
   fine but these are safest.
5. **Hedges and polarity stay explicit**: "rarely", "commonly", "does not", "is not indicated for".
6. **Conditions as clauses, not asides**: "In people with kidney disease, metformin should not be used."
7. **Dates as ISO where possible** (2024-02-29) and years in the sentence that states a changing fact.
8. **Length**: 80–2,000 words per record; longer sources are split by section, each section its own record with the
   section name in `title` ("Metformin — Adverse effects").
9. **English** unless `language` says otherwise (other languages are indexed but not read for facts yet).
10. **No opinions, no recommendations, no marketing adjectives** ("best", "leading") unless quoting a stated metric.

## 4. Per-domain minimum content (a record set is "complete" when these are present)
- **drug / substance**: class · indications · mechanism · adverse effects (common, rare) · contraindications ·
  interactions · dose range with units · pharmacokinetics (half-life) · regulatory status with date.
- **food / nutrient**: composition per 100 g with units · physiological roles ("potassium is required for…") ·
  recommended intake with unit · deficiency and excess effects · cautions.
- **asset / company**: identity (sector, listing) · revenue, margin, debt, cash — each with year · ownership and
  leadership with dates · dependencies (suppliers, customers, geography with shares) · regulation · guidance
  (hedged, dated) · litigation/sanctions with dates.
- **economic series / indicator**: definition · source agency · unit · frequency · values with dates (one sentence
  per value is fine: "US CPI inflation was 3.4% in December 2023").
- **IT / DS**: definition · what it is used for · how it works · complexity or performance numbers · dependencies /
  based on · versions with dates · known limitations.

## 5. Module manifest for the batch
```json
{"name": "metformin-sources", "domain": "medical", "tier": 1, "weight": 1.3, "language": "en",
 "chunk_words": 100, "date": "2026-11", "notes": "collected by <who>, from <which sources>, validated <date>"}
```

## 6. Validation (run before feeding the program)
```
python scripts/validate_module.py E:\research\metformin-sources
```
Reports per record: missing fields, missing/unresolvable URL, tier-3 source in a tier-1 module, text too short,
sentences without a named subject (>30% starting with a pronoun), numbers without unit/date, duplicate titles,
non-ASCII control characters. Exit code 0 only when every record passes; a `report.json` is written next to the data.

## 7. Prompt to hand to a collector (GPT or a person)
> Collect source documents on **<topic>** for a research index. Use only primary or authoritative sources
> (regulators, peer-reviewed papers/reviews, official statistics, filings, standard references); no news, blogs,
> forums or AI-written text. Output one JSON object per line with fields: title, text, source (URL), publisher,
> date (ISO), type (paper | review | filing | statistics | regulator | reference), domain (<domain>), tier (1), license,
> language ("en"). In `text`, rewrite the source's facts as plain declarative sentences, one fact per sentence, each
> sentence naming the subject by name (no pronouns across sentences), keeping every hedge, number, unit and date
> from the source, using verbs such as "is a", "is used to treat", "works by", "may cause", "should not be used in",
> "contains", "is required for", "founded", "acquired", "depends on", "reported revenue of … in <year>". Do not add
> anything the source does not state; do not summarise several sources into one record; 80–2,000 words per record,
> split long sources by section. Cover: <per-domain checklist from section 4>. Deliver as `<name>.jsonl` plus a
> `module.json` manifest with name, domain, tier 1, date and a notes line saying which sources were used.
