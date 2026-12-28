# Brief for GPT: what gramlab is, what it has, and what to build

You are helping on **gramlab**, a one-person research project (Taras). It runs on an ordinary Windows laptop without a graphics card.
Public code: https://github.com/furevych/gramlab (folder `lab/` is where you work). You also have the same lab as a small zip.
You do not need, and will not get, the 6 GB data folder. Everything below can be done on the made-up patients in `lab/truth.py`.

## The goal
A research tool that (1) finds factors that go together with a health outcome, (2) separates real ones from false ones, (3) saves them as patterns,
and (4) says which patterns can apply to one specific case, for example a patient table in a medical competition.
Special interest: non-obvious factors, medicines whose effect is hidden or faked by who receives them, and subjective against measured information.

## What is already there (do not rebuild it)
| part | state |
|---|---|
| Chat over about 8.1 million passages (Wikipedia and domain articles), always with a source | 28.5% right and 20.5% confidently wrong on 400 held-out general questions: finding articles is the weak side |
| Article picker, a small trained reranker | right article first: 34% (search alone), 70% (picker), on 375 questions |
| Data room: checked, licensed tables with read-only SQL | economy, US debt, foods, diseases, software, human metabolism, health survey, medicines |
| Health survey: NHANES, US adults, two separate rounds (2017-2020, 2021-2023), 34 columns, survey weights | 13,511 adults with measured blood pressure |
| Medicines: 450 US labels with class, use, warnings, and which body signs a side effect can move | rule-based reading, some errors |
| Relations engine `gramlab/system/relate.py` | 84 points of 100 in this lab (8 seeds); see its two failures below |
| Direction reviewer (your v0.4 / v0.5) | reviewed, see the end |

Health survey columns: age, female, education, income, ever_smoked, smokes_now, drinks_per_day, sleep_hours, sitting_minutes, bmi, waist, depression_score,
diabetes, told_hypertension, asthma, heart_failure, coronary_disease, stroke, cancer, bp_medicine, cholesterol_medicine, medicines (count), systolic, diastolic,
pulse, hba1c, cholesterol, hdl, crp, hemoglobin, white_cells, creatinine, uric_acid, vitamin_d.

## How the engine thinks
Every column has a **place** in the order of events: 0 given at birth, 1 background, 2 habits, 3 body, 4 conditions, 5 treatment, 6 measured today.
A link is corrected only for columns of an earlier or the same place. Then: found in one round and seen again in the other; still there after age and sex;
after everything earlier; through something later; could the outcome be its cause; straight or curved; different between groups; hidden by a treatment.
Lessons already paid for:
1. A medicine that helps can look harmful, because the most ill get it. Never drop "illness" from the comparison because it resembles the dose.
2. Treatment hides real factors: body weight looked unconfirmed for blood pressure in the real survey until treatment was considered.
3. A correction for treatment can create false links by itself. Whatever a correction finds must also be visible without it.
4. A plain correlation with p < 0.05 gets about 16 points in this lab.

## The contract
One file, `lab/modules/<name>.py`, with `CARD` and `run(t)`. Read `lab/table.py`: it defines the table you get, the seven verdicts, and the finding you return.
Only the Python standard library, numpy and scipy. No internet, no files, no randomness without a fixed seed, no change to the table. Under 10 seconds for 4,000 people.
"unsure" and "cannot tell" are respected answers; a confident wrong answer costs a point.

## Tasks, in order
**Task 1: `pairs`.** Scene `only_together`: two medicines that matter only together. The engine gives no answer (0 of 4). Find such pairs without raising false alarms
in the other ten scenes. Say how many pairs you tried and how you corrected for that. Return `factor` as a list of two names.

**Task 2: `missing`.** Scene `silent_patients`: unwell people skip the question, and the answers that remain show a false link. The engine is wrong 4 of 4.
Decide from the table alone when missing answers could have made a link, and then answer "cannot tell" or "unsure". Links with harmless gaps must stay "real":
add your own scene with gaps at random to prove it.

**Task 3: `scenes`.** Write 5 new scenes for `truth.py` that break `relations.py`, each a trap that happens in real medical data (for example: dropouts, two hospitals that
measure differently, repeated visits, a side effect treated by a second medicine). State the truth and why it is realistic. A scene that breaks the engine is worth more than a module.

**Task 4: `scoring`.** The evidence score 0-10 uses fixed weights that are assumptions (device or laboratory 1.0, doctor 0.7, patient 0.5). Propose weights that
predict which links are seen again in new people, learned on made-up data and tested on other scenes. Show a table: score against share seen again.

**Task 5: ideas for non-obvious factors.** A list of up to 30, each as: name, formula from the survey columns above, expected way, why, what else could explain it, and what
result would prove it wrong. They will be tested on the real survey here. Do not report expected results as found results.

## What to hand back, for each task
1. The complete file or files, not fragments. 2. The full output of `python -m lab.check <module> --seeds 8` that you really ran; if you could not run it, say so.
3. What got worse, not only what got better. 4. What it cannot do. 5. No more than one page of text.
The result is marked again here with seeds you have not seen, read line by line, and then tried on the real survey.

## Rules
- Never ask for, use or invent passwords, tokens or real patient records.
- Competition data stays on the competition's site. Do not try to decode columns that the organisers masked. Code for one competition does not go into this public repository.
- Do not present made-up numbers as measured. Do not use text written by an AI as training data for gramlab.
- No diagnosis or treatment advice. The tool shows links in groups of people, not causes and not advice for one person.

## Your Direction reviewer, v0.4 and v0.5: result of the review
- Honest work: the published scores were recounted from the raw rows and match; all 36 tests pass; the model files are the originals.
- On 20 new medical sentences (written before running): v0.4 and v0.5 both catch 15 of 20 reversals and confirm 15 of 20 correct claims, with no false alert. v0.5 adds nothing there.
- v0.5's gain is 5 of 40 coordinated cases in its own regression set and 1 of 12 in the newly selected set. Hand-written word patterns are giving less each time.
- The five misses are everyday medical sentences with a shared subject, for example "Anemia caused dyspnea and limited exercise." and "Rifampin induces the enzyme and lowers warfarin levels."
- Not merged yet. Next step worth doing: simple cause sentences from medicine ("X raises / lowers / causes Y", also passive, with "and"), at least 200, written or collected before
  touching the code, half kept closed for the final test. Use: checking that a stored relation has the right direction.
