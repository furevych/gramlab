# The judge of variables

Question (Taras, 2 January 2027): which variables are objective, fair and important, and what should count less or not at all? And can unusual indicators
replace the usual ones where those are missing?  Code: `gramlab/system/weigh.py`, test: `tests/test_weigh.py`.

| mark | how it is found |
|---|---|
| objective | who says it (device, laboratory, record 1; doctor 0.7; patient 0.5: assumptions), raised as far as the measured columns confirm it on unseen rows |
| fair | lower when the column is missing more often in one group, means something else in one group after the whole model, or has other values in the set the model will meet |
| important | how much worse the prediction on unseen rows gets when the column is mixed up, compared with shuffled copies that say nothing |
| verdict | use / use with care / weak / leave out (results of the outcome and columns empty in one set go out first, otherwise they hide everything else) |

**Unusual indicators** (`Gaps`): what somebody says, minus what the measured columns lead one to expect.

## What the trials say

Public health survey (NHANES): learned on 400 or 1,150 people of 2017-2020, tried on everybody of 2021-2023; 5 outcomes; 60 empty columns added, as in tables with many
masked counts. AUC, mean difference from "every column equal" (trees + simple model). First round 5 samples per outcome and size, second round 8 fresh ones.

| way | 400 people | 1,150 people |
|---|---|---|
| count less what patients say | -0.020 (better in 0 of 25) | -0.011 (2 of 25) |
| all three marks as weight | -0.013 (10 of 25) | -0.002 (10 of 25) |
| importance as weight, in the simple model only (fresh samples) | +0.006 (30 of 40) | +0.004 (28 of 40) |
| the same plus unusual indicators (fresh samples) | **+0.009 (29 of 40)** | **+0.007 (30 of 40)** |

So: objectivity and fairness tell a person how far to trust a column; they must not lower its weight by themselves. What people say about themselves carries
information that devices do not have. Importance may set the weight, but only in the simple model: trees choose by themselves and get worse when pushed.
The samples of one outcome share their test people, so "30 of 40" is less certain than it looks. The gain is small.

## An unusual indicator that survived

Low mood (PHQ-9 of 10 or more), people of 2017-2020. Indicator: more medicines than age, sex, body and blood explain.

| | lowest three quarters | top quarter |
|---|---|---|
| all medicines | 5-6% | 17% |
| without medicines for the mind (otherwise it is circular) | 6-7% | 15% |
| also taking out told illnesses | 6-8% | 13% |

Shares for the US population (survey weights). A tie, not a cause: pain or illnesses the survey does not ask about can explain it.

## Limits

One survey, one country, two rounds; trust by speaker is an assumption; groups tried were age and sex only. Not for decisions about a patient.
