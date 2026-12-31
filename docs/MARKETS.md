# From a news item to its effect on a market (plan, 2026-12-28)

Asked for by Taras: enter a fresh news item, get its likely effect on markets, with the path of reasoning; analytics tools, indicators and
materials for event analysis; and a method of its own beside the usual regressions.

## What the answer looks like
Event -> type and size -> how much was already expected -> channels (interest rates, demand, supply, risk, one sector) -> markets.
For each market: direction, a range, how similar past events ended (with dates and sources), and how sure. "Not enough similar events" is an allowed answer.

## Steps
1. **Materials** (collecting): articles on event studies, indicators, past shocks, forecasting, and human-like reasoning methods.
2. **Data**, each source only after its licence is read: Treasury yields; Federal Reserve exchange rates and interest rates; oil and gas prices (EIA);
   dates and values of inflation, jobs and GDP releases; Federal Reserve decisions; company filings (SEC 8-K); a public list of news events (GDELT).
   Stock and index prices are mostly under restrictive terms: a source has to be chosen.
3. **Tools**: event window, change against normal days, matched quiet days, surprise = actual minus expected, similar past events, indicator sheet before the event.
4. **Marking**: every method is judged only on later events than those it learned from, against two simple rules: "no change" and "the average of past events
   of this type". Direction, size and calibration are marked. News text and values are used as known on the day.
5. **Own methods** (to be discussed with Taras first): a map of causes whose links carry weights and gain or lose attention step by step; memory of
   similar cases; several small judges who vote; a first guess that is revised at each step. Standard methods stay as the yardstick.
6. **In the app**: a "News" box in Relations.

Limits: markets often move before the news and most of the daily change is noise. The result is an analysis with a stated uncertainty, not advice to buy or sell.

## Built 2026-12-29 (steps 2 and 3, first part)
**Data** (`markets.py`, Data tab "Markets and announcements"): daily US yields, euro, pound, yen, yuan and the broad dollar, WTI, Brent and natural gas since 2000;
the days of Federal Reserve decisions (also those without a change), inflation and jobs releases with their values. All from US government sites.
Not built: GDP (release days need another page), company filings (of use only with share prices), GDELT (free to use, but its search service often refuses
requests and its full files are too large for the laptop).

**Tools** (`impact.py`, `POST /api/market`): move around an event; comparison with quiet days that had no announcement; indicator sheet of the eve; similar past
events; estimates "nothing happens", "average", "similar", "regression"; marking on later events only. Fewer than 12 similar events: no estimate.
**Surprise**: published market forecasts are sold, not free, so the value of the month before stands in for "expected"; for the Fed, the 3-month yield.
Values of jobs are today's revised ones.

**Test** (`python tests/test_markets.py`, made-up market with known effects): planted effect found in 4 of 4 worlds (right direction 87-90%), false alarms 9 of 240
where nothing was planted, the same answer when all later data are removed.

**Share prices: to be chosen by Taras.** (a) A provider with a free personal key, such as Alpha Vantage; he creates the key himself and it stays on his laptop;
(b) a data set on Kaggle whose licence allows it, used inside Kaggle; (c) no share prices for now: yields, dollar and oil only.

## Ideas for a method of its own (for discussion, nothing built)
Example: 15 June 2022, the Fed raises by 75 points, the largest step since 1994. The 2-year yield **fell** 25 points, the 10-year 16, the dollar 0.8%. In the four market
days before, the 2-year yield had risen 67 points. The usual methods said +1 to +2 points.

1. **The gap.** First ask what the market already believes (how far the 3-month and 2-year yields have moved, how fast), then let only the difference act, with its sign.
   June 2022: 75 was already in the price and more was feared, so relief: yields down.
2. **A map with attention.** Nodes: inflation, Fed path, growth, fear, dollar, oil. The news lights one node; at each step the strongest two or three pass it on over weighted links and
   the rest fades; it stops when little is left. The path is the explanation. June 2022: hike -> Fed path -> growth fear -> long yields down.
3. **Memory with a comparison.** Recall the five nearest cases, then name what is different today and correct for it, instead of taking their average.
   June 2022: nearest is 4 May 2022 (+50, 2-year -12); difference: a much larger rise beforehand, so a stronger fall.
4. **A table of judges.** An inflation judge, a growth judge, a trend judge and a sceptic ("nothing happens") each give a range; the weight of each follows its record in similar
   weeks, and disagreement widens the range.

Suggestion: 1 as the first step, 4 to weigh, 2 to explain. The stories above were told knowing the outcome; only the test on later events decides, against the table in RESULTS.md.

## Decided 2026-12-30: Taras's method, and what it can do here
His choice: varying-coefficient regression, conditional gating, residual analysis, hierarchical inheritance, dynamic feature selection (`nodes.py`, docs/PREDICT.md). It is strong on ordinary
tables. For the **direction** after Fed, inflation and jobs news it is no better than "nothing happens", like every other method (RESULTS.md): the few published numbers do not hold it.
The **size** of the next move can be told: movement of the last 1, 5, 22 and 63 days plus the calendar of announcements (Corsi's HAR, 2009). `Market.size`, Predict tab, "Market news".
Next for direction: market forecasts before the news (sold, not free) or share prices.
