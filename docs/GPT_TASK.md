# Task for a data collector (GPT) — copy everything below the line into the chat, one module at a time

The block is self-contained: the collector does not need the repository. Replace the `<…>` parts for other modules
using the blocks in docs/DATA_WISHLIST.md. Output goes through `python scripts/validate_module.py <folder>` before
it is scanned as a data module.

---

You are collecting source documents for a research index that reads facts from text. Quality and traceability
matter more than quantity: a record that cannot be traced to one authoritative source is worthless to me.

## Topic for this batch
**Module name:** `drug-monographs`
**Domain:** medical
**Scope:** the 60 most prescribed drugs in the United States (start with: metformin, atorvastatin, lisinopril,
levothyroxine, amlodipine, metoprolol, omeprazole, simvastatin, losartan, albuterol, gabapentin, hydrochlorothiazide,
sertraline, furosemide, acetaminophen, ibuprofen, amoxicillin, prednisone, warfarin, apixaban, insulin glargine,
pantoprazole, escitalopram, rosuvastatin, montelukast, tramadol, clopidogrel, tamsulosin, fluoxetine, carvedilol).

## Allowed sources (tier 1 only)
FDA labels on DailyMed (dailymed.nlm.nih.gov), EMA Summaries of Product Characteristics, StatPearls / NCBI
Bookshelf, Merck Manual Professional, NIH MedlinePlus Drug Information, peer-reviewed reviews on PubMed.
Not allowed: news, blogs, forums, Wikipedia, drug-store or pharma marketing pages, AI-written summaries, anything
without a URL.

## Output format
One JSON object per line (JSONL), UTF-8, no commentary around it. Fields, all required:

```
{"title": "Metformin — Adverse effects",
 "text": "<80–2000 words, see text rules>",
 "source": "https://www.ncbi.nlm.nih.gov/books/NBK518983/",
 "publisher": "StatPearls / NCBI Bookshelf",
 "date": "2024-02-29",
 "type": "review",
 "domain": "medical",
 "tier": 1,
 "license": "CC BY-NC-ND 4.0",
 "language": "en"}
```
- `type` is one of: paper | review | filing | statistics | regulator | reference.
- `date` is the publication or last-revised date of that source page, ISO format.
- `license` is the licence stated on the source (public domain, CC BY, CC BY-SA, CC BY-NC-ND, or "terms of use
  permit research copying"). If you cannot find it, write "unknown" — I will decide whether to keep the record.
- One record = one source page (or one section of it). Never merge several sources into one record.
- Long sources are split by section; the section name goes into `title` after an em dash:
  "Metformin — Mechanism", "Metformin — Contraindications".

## Text rules (a program reads the sentences, so write for it)
1. Name the subject by name in **every** sentence: "Metformin reduces…", never "It reduces…" or "The drug…".
2. One fact per sentence, declarative, present tense or simple past. No headings, bullets, tables or questions inside
   `text`; a list becomes "Metformin's common adverse effects include nausea, diarrhea and abdominal discomfort."
3. Every number keeps its unit and, where the fact can change over time, its year:
   "The elimination half-life of metformin is approximately 6.2 hours." "The usual adult dose is 500 to 2550 mg per day."
4. Use plain relation verbs: is a / belongs to the class / is used to treat / is indicated for / works by …ing /
   inhibits / activates / increases / decreases / may cause / commonly causes / rarely causes / should not be used in /
   is contraindicated in / interacts with / increases the plasma concentration of / is metabolized by / is excreted by /
   was approved by the FDA in <year>.
5. Keep every hedge and negation from the source exactly: "rarely", "in up to 30% of patients", "is not indicated for".
6. Conditions as full clauses: "In patients with an eGFR below 30 mL/min/1.73 m², metformin should not be used."
7. Do not add anything the source does not state. Do not paraphrase a number. Do not give advice or opinions.

## What must be covered for each drug (one or more records per item)
class · indications · mechanism of action · adverse effects (common and rare, with frequencies where given) ·
contraindications · interactions (drug–drug and drug–food) · dose range with units · pharmacokinetics (half-life,
metabolism, excretion) · pregnancy / renal / hepatic notes · FDA approval year and current status.

## Deliverables
1. `drug-monographs.jsonl` — all records.
2. `module.json`:
   `{"name": "drug-monographs", "domain": "medical", "tier": 1, "weight": 1.3, "language": "en",
     "chunk_words": 100, "date": "<YYYY-MM>", "notes": "collected by <who>, sources: DailyMed, StatPearls, …"}`
3. A short list of drugs or items you could **not** source from an allowed publisher — leave them out rather than
   fill them from a weaker source.

Before you finish, check your own output against these tests, which are the ones my validator runs: every record has
all ten fields; every `source` is a resolvable URL; no record under 80 words; fewer than 30% of sentences start with
a pronoun; every number has a unit or a year; no duplicate titles; the subject's name appears in the text.

---

## Template for the next modules
Keep the whole block; change **Module name / Domain / Scope / Allowed sources / What must be covered**, and the
example record. The per-domain checklists:

- **food / nutrient** (`nutrient-composition`, `dietary-reference-intakes`): composition per 100 g with units and the
  USDA FDC id; physiological roles ("Potassium is required for nerve impulse transmission"); RDA/AI and upper limit by
  age and sex; deficiency and excess effects; absorption factors; interactions with drugs. Sources: USDA FoodData
  Central, NIH Office of Dietary Supplements, EFSA.
- **pathway / physiology** (`biochemical-pathways`, `human-physiology`): what each molecule, enzyme, pump, receptor or
  organ does, what regulates it, what it is required for, normal ranges with units. Sources: OpenStax Biology and
  Anatomy & Physiology (CC BY), Reactome, KEGG pathway descriptions, NCBI Bookshelf textbooks.
- **economic series** (`economic-series`): definition, source agency, unit, frequency, then one sentence per
  observation: "US CPI inflation was 3.4% in December 2023 (BLS)." Sources: FRED, BLS, BEA, World Bank, ECB, IMF.
- **company** (`company-fundamentals`, `company-events`): sector and listing; revenue, net income, operating cash
  flow, total debt, cash, shares outstanding, employees — each with the fiscal year; segment and geographic revenue
  shares; leadership with dates; major customers/suppliers with shares when disclosed; dated events (leadership
  change, acquisition, guidance, lawsuit, sanction). Sources: SEC 10-K/10-Q/8-K (EDGAR), company annual reports,
  exchange filings.
- **IT / DS** (`algorithms-and-data-structures`, `software-and-frameworks`, `ml-methods-and-models`,
  `standards-and-protocols`): definition, what it is used for, how it works, complexity or benchmark numbers with
  dataset and year, dependencies, versions with release dates, known limitations. Sources: official documentation,
  RFCs, textbooks (CC BY where possible), peer-reviewed papers, arXiv.
- **general** (`wikidata-facts`, `country-profiles`): one sentence per fact with the year: "The population of Canada
  was 36,991,981 in 2021 (Statistics Canada)." Sources: Wikidata (CC0), national statistics offices, CIA World
  Factbook (public domain), World Bank.
