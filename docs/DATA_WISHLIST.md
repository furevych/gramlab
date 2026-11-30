# Data modules to collect — not in the model today, usable the moment they are scanned

Each entry: what to collect, where from (tier-1 sources), the record shape, the questions it unlocks. Give the
collector docs/DATA_SPEC.md plus one block below. Module names are the `name` in module.json.

## Medicine · chemistry · nutrition (your first field)

1. **drug-monographs** — tier 1 · ~300 records to start (top prescribed drugs)
   Sources: FDA labels (DailyMed), EMA SmPC, StatPearls/NCBI Bookshelf, Merck Manual professional.
   Per drug: class, indications, mechanism, adverse effects (common / rare with frequencies), contraindications,
   interactions (drug–drug, drug–food), dose ranges with units, half-life, pregnancy/renal/hepatic notes, approval date.
   Unlocks: side effects of X, how does X work, can X be taken with Y, dose of X — with support counts across sources.

2. **drug-interactions** — tier 1 · pairs as records ("Metformin and contrast agents")
   Sources: FDA labels (Drug Interactions sections), Liverpool interaction checkers' public pages, StatPearls.
   Shape: "X increases the plasma concentration of Y by inhibiting CYP3A4. Co-administration of X and Y may cause Z."
   Unlocks: pathway questions between two drugs; the "caution" slot of the drug frame.

3. **nutrient-composition** — tier 1 · USDA FoodData Central (public domain), ~500 common foods
   Shape, one sentence per nutrient: "A raw banana contains 358 mg of potassium per 100 g (USDA FDC 173944, 2019)."
   Plus per nutrient: "Potassium is required for nerve impulse transmission and muscle contraction."
   Unlocks: your banana → potassium → nervous system chain with real numbers; "foods rich in magnesium".

4. **dietary-reference-intakes** — tier 1 · NIH ODS fact sheets, EFSA DRVs
   Per nutrient: RDA/AI by age and sex with units, upper limits, deficiency signs, excess signs, absorption factors
   ("Vitamin D increases calcium absorption"), food sources, interactions with drugs.

5. **biochemical-pathways** — tier 1 · textbook/reference level (OpenStax Biology & A&P, CC BY; KEGG descriptions;
   Reactome pathway summaries) · ~200 records
   Per pathway/molecule: "Magnesium is a cofactor for ATP-dependent enzymes." "The sodium–potassium pump maintains
   the resting membrane potential." "NMDA receptors are blocked by magnesium at resting potential."
   Unlocks: the intermediates for pathway questions (how does X affect the nervous / cardiovascular / immune system).

6. **human-physiology** — tier 1 · OpenStax Anatomy & Physiology (CC BY), split by section · ~400 records
   Organ systems, what regulates what, normal ranges with units (blood pressure, glucose, electrolytes).
   Unlocks: the target side of pathway questions; "normal range of X".

7. **conditions-and-diseases** — tier 1 · NIH/NHS/CDC condition pages, StatPearls · ~300 records
   Per condition: definition, causes, risk factors, symptoms, diagnosis criteria with numbers, first-line treatment,
   complications, prevalence with year.
   Unlocks: "what causes X", "how is X treated", condition ↔ drug links in both directions.

8. **lab-tests-and-ranges** — tier 1 · MedlinePlus lab tests (public domain), Mayo Clinic Laboratories reference values
   Per test: what it measures, units, reference range by age/sex, what raises/lowers it, which drugs interfere.

9. **chemical-properties** — tier 1 · PubChem (CC0), NIST WebBook · ~500 compounds
   One record per compound: formula, molar mass, melting/boiling points with units, solubility, pKa, hazards, uses.
   Unlocks: numeric chemistry questions; the chemfood shard today has prose only.

## Finance · economics

10. **economic-series** — tier 1 · FRED (Fed), World Bank, BLS, Eurostat · one record per series, one sentence per
    observation: "US CPI inflation was 3.4 percent in December 2023 (FRED CPIAUCSL)."
    Series: policy rates, CPI, unemployment, GDP growth, 10-year yields, money supply, oil, FX majors — monthly/quarterly, 2000→now.
    Unlocks: trends, "how did inflation move in 2022", inputs for scenario slots and base rates.

11. **company-fundamentals** — tier 1 · SEC filings (10-K/10-Q, XBRL "Financial Statement Data Sets", public domain) · S&P 500 to start
    Per company-year: revenue, net income, operating cash flow, total debt, cash, shares outstanding, employees,
    segment and geographic revenue shares, top customers if disclosed, risk-factor headlines.
    Unlocks: the asset frame's business/financial/dependency slots with dated numbers; peer comparison.

12. **company-events** — tier 1/2 · SEC 8-K headlines, company press releases (tier 2), court dockets
    Dated events: CEO/CFO changes, acquisitions with price, buybacks, guidance changes, lawsuits, fines, recalls.
    Shape: "On 2023-05-25 Nvidia raised its revenue guidance to US$11 billion for the quarter."
    Unlocks: timeline and human-factor slots.

13. **market-structure-and-instruments** — tier 1/2 · SEC/FINRA investor pages, central bank explainers, CFA-style references
    Definitions and mechanics: bonds, options, ETFs, repo, yield curve, short selling, margin, indices and how they are weighted.

14. **financial-history** — tier 2 · encyclopaedic + central bank histories · ~100 records
    Crises and bubbles with dated numbers (1929, 1987, 2000, 2008, 2020): what rose how much, leverage, policy response.
    Unlocks: base rates for the bubble-indicator slot ("valuation vs history").

15. **regulation-and-tax** — tier 1 · IRS, SEC, Federal Reserve, ECB pages
    Rules with thresholds and dates: capital requirements, disclosure rules, tax brackets, reporting deadlines.

## IT · data science

16. **algorithms-and-data-structures** — tier 1 · CLRS-level references, Wikipedia (tier 2), official docs
    Per item: definition, what it is used for, how it works (steps), time/space complexity, variants, limitations.

17. **software-and-frameworks** — tier 1 · official documentation (Python, PostgreSQL, Kubernetes, Git, PyTorch…)
    Per tool: what it is, used for, architecture, versions with dates, dependencies, known limits, security notes.

18. **ml-methods-and-models** — tier 1 · arXiv abstracts (already fetchable) + model cards + papers-with-code summaries
    Per method/model: task, architecture, parameters, training data, benchmark numbers with dataset and year, licence.
    Unlocks: "how does X compare to Y on benchmark Z" with numbers.

19. **standards-and-protocols** — tier 1 · RFCs (IETF), W3C, ISO summaries
    Per protocol: purpose, layers, message formats, ports, versions with dates, security considerations.

20. **statistics-and-experiment-design** — tier 1 · OpenIntro / OpenStax Statistics (CC BY), NIST handbook
    Tests, assumptions, when to use which, effect sizes, common errors; formulas written as sentences.

## General layer (small but high leverage)

21. **wikidata-facts** — tier 1 · Wikidata (CC0) exported as sentences for the 100k most-linked entities:
    "Tokyo has a population of 14,094,034 (2023). Tokyo is the capital of Japan. Nvidia was founded on 1993-04-05."
    Unlocks: exact attribute answers (population, capital, dates, founders) with dates for every domain.

22. **units-and-conversions** — tier 1 · NIST SI brochure, BIPM · ~100 records
    Definitions, conversion factors, typical magnitudes; feeds the exact solvers.

23. **country-profiles** — tier 1 · CIA World Factbook (public domain), World Bank
    Per country: population, GDP, currency, government, capital, main exports, with years.

## Order I would collect in
1 → 3 → 5 → 10 → 11 → 21 → 7 → 16 → 17 → 12, then the rest. The first six unlock the questions you asked today
(metformin, magnesium, banana, Nvidia, inflation) with tier-1 numbers; 21 fixes the general layer's attribute
answers across the board.
