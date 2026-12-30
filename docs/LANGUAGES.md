# Other languages: Russian first, then Spanish and French (plan, 2026-12-28)

Asked for by Taras: when few good English articles remain, collect Russian ones, translate them into English and label
them RU; then Spanish and French where unique English material is missing.

## Why now
The English queues are nearly used up (2026-12-28): finance-basics 6 left of 4,063 stored, medicine-basics 7 (1,913),
world-basics 39 (3,247); magnesium, housing and transformers 0. fed-monetary-policy still has 416, but its next titles
are far from the topic ("Ghana Petroleum Funds").

## How much there is (Wikipedia's own quality marks; share without an English article from samples of 87-200 titles)
| language | rated articles | no English article, about |
|---|---|---|
| Russian | 2,274 featured, 5,341 good, 10,040 solid | 170 + 800 + 3,600 |
| Spanish | 1,432 featured, 3,921 good | 300 |
| French | 2,290 featured, 4,340 good | 300 |

Rough: the samples were taken at four points of the alphabet. Many of the Russian ones seen are places, history and
military subjects, not medicine or finance.

## When a language is opened
Per topic: fewer than 50 titles left in the English queue, or the last 100 English pages gave fewer than 10 accepted.
Order: English, Russian, Spanish, French.

## What is taken
1. Rated article with no English article.
2. Article on a wanted topic whose English version is missing or under half its length: only the sections English lacks.
3. Never: news, politics of the day, forums, pages without a clear free licence.
Later, only after a licence check page by page: CyberLeninka (RU), SciELO (ES), HAL (FR).

## Translation
Open models (OPUS-MT family, CC BY 4.0), run on Kaggle in batches; no text by Claude or GPT. The original sentence is
stored beside every English one. A sentence is dropped when: numbers, dates or units differ from the original; the
length is far off; text repeats; or translating it back gives something different.

## Label
`language: ru`, `translated: true`, `original_title`, `original_url`, translation model. The answer shows
**[RU, translated]** with the original sentence and link; [ES] and [FR] in the same way.

## Rules in an answer
- English wins when both answer the question. A translated passage must be clearly better to be shown.
- Medicine: a translated page never gives a dose or a treatment as fact without an English source that agrees
  (medicines and guidelines differ between countries). Law and tax: the country is named.
- Not used to train the picker or reader until the checks below are passed.

## Steps and gates
1. `lang.py`: queue of candidates, licence and label fields, "no English" check. 
2. Pilot: 100 Russian articles, translated. Gate: 100 random sentences read; at least 95 keep the meaning, 0 wrong numbers.
3. Exam: 100 new questions answered only by these articles, and the usual 400. Gate: the 400 must not fall.
4. Russian in full (featured, good, then solid).
5. Spanish and French, the same pilot of 100 each.

## Pilot, round 1 (Dec 29, 2026): not passed
100 articles, 13,980 sentences, 278,523 words. OPUS-MT kept 91.4% after the checks, but of 100 kept sentences read one by
one **55 keep the meaning and 1 has wrong numbers** (gate: 95 and 0). Usual mistakes: names translated or replaced
("Женька" → "the reaper", "Серебрякова" → "Silver"), special words invented ("фонем" → "frames", "холст, масло" →
"holst, butter"), who did what turned round. Translating back does not catch these: average likeness 0.563 for all.
The second model (MADLAD-400-3B) did not fit into memory. Round 2: one copy on each GPU, small batches.
Nothing from round 1 goes into gramlab.

## Pilot, round 2 (Dec 29, 2026): better, not passed
MADLAD-400-3B on both GPUs, 61 minutes in all; 94.8% of 13,980 sentences kept. Of 100 kept sentences read one by one **81 keep the meaning, 0 wrong
numbers** (OPUS-MT: 55 and 1, on its own sample). What is still wrong: rare words ("осел в местности" -> "donkeys settled", "конокрад" -> "co-robber",
"берёста" -> "brest", "штампы" -> "stamps"), names ("Пюхяранта" -> Pyhäjärvi, another town; "Белобережская пустынь" -> "Belokrasnaya Desert"; "Р-29Р" -> "P-29R"),
and now and then who did what.

Round 3, planned:
1. Names and terms from Wikipedia itself: a linked word in a Russian article often has an English page, so its English name is known. A sentence whose
   translation does not hold that name is repaired or dropped.
2. The larger model of the same family (MADLAD-400-10B, both GPUs together) on 2,000 sentences first.
3. A sentence is kept only when both models say much the same.
The gate stays: 95 of 100, 0 wrong numbers. Nothing goes into gramlab before that.
