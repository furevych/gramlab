# Tasks for a data collector (GPT) — finance modules. Paste one block at a time.

Same record format and text rules as docs/GPT_TASK.md (one JSON object per line: title, text, source URL, publisher,
date ISO, type, domain "finance", tier 1, license, language "en"; declarative sentences naming the subject; every number
with unit and year; nothing the source does not state). Deliver `<name>.jsonl` + `module.json` + a gaps note.

---

## Block A — `economic-series`
**Scope:** the 24 series below, United States unless stated, annual values 2000–2025 and the latest 24 monthly values.
Sources: FRED (fred.stlouisfed.org/series/<ID>), BLS, BEA, Federal Reserve H.15, ECB, World Bank. License: public domain.
Series: CPIAUCSL (CPI, and its 12-month % change as "US CPI inflation"), CPILFESL (core CPI), PCEPI, UNRATE, PAYEMS,
GDPC1 (real GDP) and its annual growth, GDP (nominal), FEDFUNDS, DGS2, DGS10, T10Y2Y (10y–2y spread), MORTGAGE30US,
M2SL, WALCL (Fed balance sheet), GFDEBTN (federal debt), FYFSD (federal deficit), HOUST, CSUSHPINSA (Case-Shiller),
UMCSENT, DCOILWTICO (WTI), DTWEXBGS (dollar index), SP500 (annual close), BAMLH0A0HYM2 (high-yield spread), VIXCLS.
**Record shape:** one record per series: first the definition, source agency, unit and frequency, then one sentence per
observation: "US CPI inflation was 3.4% in December 2023 (BLS, CPIAUCSL)." "The effective federal funds rate was 5.33%
in July 2024." Annual values as "in 2023"; monthly as "in <Month> <year>". Split long series into "<Series> — 2000–2012"
and "<Series> — 2013–2025" records.

## Block B — `company-fundamentals`
**Scope:** the 40 largest US-listed companies by market capitalisation plus NVIDIA, Tesla, Intel, AMD, Boeing, Pfizer,
Moderna, Walgreens, Rivian, Coinbase — fiscal years 2019–2025.
Sources: SEC EDGAR 10-K / 20-F filings (sec.gov), company annual reports; XBRL "Financial Report" data is acceptable
when the filing URL is given. License: public record.
**Per company, per fiscal year, one record "<Company> — FY2024":** revenue; net income; operating cash flow; capital
expenditure; total debt; cash and equivalents; shares outstanding; employees; R&D; gross margin; segment revenue shares
("Data Center was 78% of revenue in fiscal 2024"); geographic revenue shares; largest customer or supplier
concentration if disclosed ("one customer accounted for 13% of revenue in fiscal 2024"); CEO and tenure; auditor;
fiscal-year end date. Each with the unit and the fiscal year in the sentence.

## Block C — `company-events`
**Scope:** the same companies, 2019–2025, dated events from 8-K filings and press releases on the company's investor
site: CEO/CFO changes, acquisitions and divestitures with price, guidance issued or withdrawn (keep the hedges),
major lawsuits, regulatory actions, sanctions, recalls, large layoffs, stock splits, dividend initiations, buyback
authorisations with amount, credit-rating changes. Sources: sec.gov 8-K, the company's own newsroom, regulators
(FTC, DOJ, SEC, FDA). License: public record.
**Record shape:** one record per company per year, one sentence per event: "On 2024-06-07 Nvidia executed a 10-for-1
stock split." "In February 2024 Nvidia guided first-quarter fiscal 2025 revenue to US$24.0 billion, plus or minus 2%."

## Block D — `financial-history` (background for base rates)
**Scope:** 25 episodes — 1929 crash, 1973 oil shock, 1979–82 Volcker disinflation, 1987 crash, Japan 1989–1992,
S&L crisis, 1994 bond crash, Mexico 1994, Asia 1997, LTCM/Russia 1998, dot-com 2000–02, Enron/WorldCom, 2007–09
subprime, euro crisis 2010–12, taper tantrum 2013, oil 2014–16, China 2015, Covid 2020, meme stocks 2021,
inflation 2021–23, UK gilts 2022, FTX, SVB 2023, Evergrande, 2024 yen carry unwind.
Sources: Federal Reserve History (federalreservehistory.org), FDIC, BIS, IMF, NBER papers, central-bank reports.
**Per episode:** dates, trigger, peak-to-trough numbers (index declines, rate moves, defaults, GDP loss, unemployment
peak), policy response with dates, duration of recovery, what indicators preceded it — each as a sentence with numbers
and years, nothing interpretive beyond what the source states.

## Block E — `regional-indicators` (city / metro / state indicator sheets)
**Scope:** New York City, New York State, Long Island, Northern New Jersey, Boston, Philadelphia, Chicago, Los Angeles,
San Francisco Bay Area, Miami, Hong Kong, Singapore, London, Tokyo — monthly or annual 2000–2026 as published.
Sources: BLS (metro employment, unemployment rate, CPI by metro), state labor departments (NYSDOL, NJDOL), Census
Bureau (population, median household income, bachelor's share), BEA (metro GDP), FHFA house price index (public
domain; Zillow ZHVI/ZORI only if their terms allow research copying, else leave out), HK Census and Statistics
Department, Singapore DOS, ONS, Japan Statistics Bureau.
**Record shape:** one record per area per indicator: definition, source, unit, frequency, then one sentence per
observation: "New York City total nonfarm employment was 4,819 thousand in October 2026 (BLS, seasonally adjusted)."
"The New York City unemployment rate was 4.7% in October 2026." "Finance employment in New York City was 507 thousand
in 2025." Sector employment (finance; leisure and hospitality; professional and business services; education and
health), labor force, population, median home price, rent index, metro GDP, 10-year population growth, 5-year job
growth. Give the area name in every sentence exactly as the article title ("New York City", not "the city").
