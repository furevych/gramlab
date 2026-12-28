# Relations tab

Which factors go together with an outcome, which of these links survive, and which could apply to one case.
`gramlab/system/relate.py` (numpy + scipy, one file) does the statistics; `relroom.py` keeps results, hypotheses and chat answers;
`health.py` collects the data. API: `POST /api/relate` `{action: list | columns | scan | result | idea | case | upload | places}`.

## Data (Data tab)
| dataset | what | licence |
|---|---|---|
| health-survey | NHANES adults, 2017-March 2020 and Aug 2021-Aug 2023, 34 columns, with survey weights; medicine names only in the first round | US government, public domain |
| medicines | about 450 US prescription labels: class, use, interactions, 15 body signs that side effects can move up or down | CC0 (openFDA) |
| medical-relations | treats, symptom, risk factor, cause, interaction | CC0 (Wikidata) |

## Verdicts
| verdict | meaning |
|---|---|
| holds | seen in one group of people and in others, and stays after correction for everything earlier |
| too little and too much | a curve with its turning point inside the usual range |
| opposite of first impression | the sign changes among comparable people (a medicine that goes to the sickest) |
| may belong to something later | disappears when body and conditions are the same: works through them, or they are the real reason |
| explained by others / by age and sex | the link belongs to the named factors |
| result of the outcome | given or said because of the outcome, so it cannot be judged |
| idea only | visible once, not confirmed |

Evidence 0-10: seen again in other people 3, survives correction 3, hard to explain away 2, source of the information 1 (device, laboratory 1;
doctor 0.4; patient 0: an assumption, `TRUST`), already described elsewhere 1.

## Tests on made-up data with known truth (2026-12-27)
Pure noise: 0 of 40 survey scans and 0 of 40 ordinary files gave a false link. A helpful drug given to the weakest patients: called harmful in 0 of 60 files.
A U-shaped sleep effect planted at 7.3 hours: found at 7.29.

## Limits
Links, not proof of cause. Correction covers only what is in the table. The order of events is an assumption: check it for your own table.
A competition whose rules keep the data on the platform: do not load it here; copy `relate.py` into the notebook there.
