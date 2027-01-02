# Predict tab: a table in, checked predictions out
`gramlab/system/tabular.py` (reading, traps, methods, mix, explanation), `nodes.py` (own method), `predroom.py` (files, runs). CPU only: numpy, scipy, scikit-learn; LightGBM, CatBoost, XGBoost when installed.
On Kaggle: `notebooks/gramlab-predict.ipynb` (attach a competition, Save & Run All, take `submission.csv`).

## Use
1. Add `train.csv` (and `test.csv`, `sample_submission.csv`). The column that the test file lacks is chosen as the one to predict; rows without an answer are predicted too.
2. *Columns and test*: untick what would not be known when you predict; name the column of rows that belong together (a person, a shop) or the time column.
3. Train. Read the warnings first, then the table. Save the predictions, or save them in the form of the sample file.
4. The trained model stays: choose another table under "Use the trained model on".

Good for: tabular competitions, sales or demand per item, late or lost orders, prices, risk groups. Not for: pictures, sound, long texts, time series that must be continued far ahead.

## The own method, Nodes (Taras's plan, 2026-12-30)
| Part of the plan | In the code |
|---|---|
| varying-coefficient regression | every node holds its own effects of a few columns |
| conditional gating | a node applies behind a condition; the border is hard or soft, drawn anew for every tree |
| residual analysis | a node is placed where most is left unexplained, and learns only that |
| hierarchical inheritance | first global effects, then a child adds its difference to its parent's, held back towards zero |
| dynamic feature selection | every node chooses its columns by their tie to what is left there |

Nearest relatives: gradient boosting with linear leaves, soft trees, varying-coefficient trees. New here is the combination, not the parts.

## Test (27 public tables that were not used while building; PMLB; up to 3,000 rows; 3 parts; same rows for all; rivals with ordinary settings)
| Method | mean place of 7 | best on | error against LightGBM |
|---|---|---|---|
| Mix of all four | 1.5 | 17 | 0.84 |
| Nodes | 3.1 | 5 | 0.90 |
| Gradient boosting (scikit-learn) | 3.7 | 1 | 0.97 |
| LightGBM | 4.5 | 2 | 1.00 |
| Random forest | 4.6 | 1 | 1.16 |
| Random trees | 4.8 | 0 | 1.20 |
| Linear | 5.6 | 5 | 1.92 |

Nodes had less error than LightGBM on 21 of 27, the mix on 25. Error: squared error for numbers, log loss for classes; geometric mean. The linear method was repaired for
several classes after this run, so its line is too low. Limits: small tables, no tuning of the rivals; winners of real competitions add their own columns and knowledge of the subject.

## Since 2027-01-02: new columns and strong partners
`columns.py` makes ratios, differences, products, a number against the usual of its group, pairs of categories, and keeps only those that explain what a quick model still gets wrong. CatBoost and LightGBM
get them in extra members of the mix. LightGBM (three settings), CatBoost and XGBoost join when they are installed; the app fetches them at the first run. When time is short the last methods are left out, and told.
On 31 fresh tables (up to 3,000 rows) the new mix had less error than the old one on 25, than a LightGBM tuned for each table on 25, than CatBoost on 25; the median gain is 2-3%. Nodes alone is about level with plain LightGBM there
(14 better, 17 worse): its use is in the mix. Details: RESULTS.md.

## Honesty rules in the code
Scores only on rows not seen; the mix for each part is chosen on the other parts; codes made from the answer come from other rows; "nothing learned" is always in the table; the claim
"no reliable prediction" when the range touches zero (0 false claims in 6 tables of pure chance); warnings for a column that gives the answer away, copies, a different test file.
`python tests/test_tabular.py`
