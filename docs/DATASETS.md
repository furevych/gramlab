# The data room (Data tab)

Structured tables for analytics, kept apart from the text index. Files: `<data>/datasets/<name>/<name>.sqlite` + `dataset.json`.
Code: `gramlab/system/datasets.py`; API: `POST /api/datasets` `{action: list | collect | query | csv}`.

| dataset | source | licence |
|---|---|---|
| world-economy | World Bank API, 28 indicators | CC BY 4.0 |
| us-treasury | Treasury Fiscal Data API | public domain |
| foods | USDA SR Legacy (April 2018, final) | CC0 |
| diseases | Human Disease Ontology (SNOMED codes left out: separate licence) | CC0 |
| software | endoflife.date (descriptions left out: CC BY-SA) + CISA KEV | MIT, CC0 |
| health-survey, medicines, medical-relations | see RELATIONS.md | public domain, CC0 |
| human-metabolism | Human-GEM + WikiPathways, `scripts/build_metabolism_db.py` | CC BY 4.0, CC0 |

A collector builds a new file, runs its checks (complete download, unique keys, no broken links, plausible ranges, known
values, no table more than 10% smaller than before) and swaps it in only if all pass. Queries are read-only with a time
and a row limit.

## The chat reads the tables

`gramlab/system/tables.py`, before the article search. A question is taken only when every word of it is understood (what, about whom, when);
"why was inflation high in Ukraine" still goes to the articles. The answer names the year and the source; a missing year gives the nearest one and says so.
Understood: country indicators, rankings, comparisons, series; US debt and exchange rates; nutrients in foods; end of support, newest version, CVE numbers;
ICD-10 codes. Of the 10,400 training and exam questions it takes 13. Everyday foods have fixed entries (`COMMON`); other matches name their alternatives.
