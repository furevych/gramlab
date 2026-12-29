# Science, mathematics, language, technology (plan, 2026-12-28)

**1. Articles (collecting since 2026-12-28 23:18).** Full English articles from Wikipedia's lists of vital articles, level 5.
Five reading lists that take turns; an article already on another list is skipped.

| list | subjects | titles |
|---|---|---|
| science-basics | physics, chemistry, astronomy, earth science | 4,274 |
| math-basics | mathematics, measurement | 1,425 |
| biology-basics | biology | 1,004 |
| language-basics | linguistics, grammar, writing, languages | 607 |
| technology-basics | computing, engineering, energy, materials, instruments | about 2,000 |

**2. Fact tables (built 2026-12-29, `science.py`, Data tab "Science facts and formulas").** Exact numbers do not belong in running text. New collector `science-facts`: chemical elements,
physical constants (NIST), SI units and conversions, planets, languages (family, speakers, script), programming languages (year,
type). Each table has checks like the medical ones; the chat answers from the table first, with its source.

**3. Formulas (built 2026-12-29).** Wikipedia's plain text damages formulas. Name, formula, meaning of each symbol and unit are to be
kept as their own records, so that a formula is shown whole or not at all.

**4. Test (built 2026-12-29).** 100 new science questions kept apart, asked before and after. The 400-question exam must not fall.

Order with docs/LANGUAGES.md: English science first; Russian opens when a list is nearly used up.

## What was built on 2026-12-29
Elements (118), constants (328, CODATA 2022) and planets (NASA) are part of the app and work without internet. Languages, programming languages and formulas
come from Wikidata when the table is collected in the Data tab (about 5 minutes, 65 seconds between requests); until then those questions go to the articles.
Unit conversion now also knows pressure, energy, power, force and data sizes.
**Checks** (`python tests/test_science.py`): 46 questions answered from the tables, 30 similar-looking ones passed on, 1 of 10,500 other questions taken (rightly).
The Wikidata part was tested on made-up answers in Wikidata's form; the first real collection happens on the laptop.
**Science exam:** `data/gym/science.jsonl`, 100 questions written by the contributors of OpenTriviaQA (CC BY-SA 4.0), chosen by rule. It runs after the two usual
exams and has its own line. The questions are trivia of mixed quality, so only the change between versions counts, not the level.
