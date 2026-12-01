# Teaching loop — comprehension that grows from use

**What learns.** `gramlab/system/bank.py`: a bank of question *templates* (X = subject) with type and attribute.
Hand-written rules read a question first; when they return "unknown", no subject, or a generic guess (a bare phrase,
"<anything> <attribute>"), the bank is tried. A template is a tolerant regex (two extra words allowed between template
words, one-letter typos ignored in words of 5+ letters), so one correction covers its paraphrases. Seed: 256 templates
(`gramlab/system/data/question_bank.jsonl`); yours: `<data>/user/question_bank.jsonl`.

**How it learns.** Under every answer: *read as: type · attribute · subject (rule | learned shape | guess | not
understood)* with a "read it so" control. A correction becomes a template only if the subject is an article or a
name the index knows — a mislabel cannot enter. The same gate applies to a teacher's batch.

**Teacher batch.** `POST /api/teach_batch {"items": [{"question", "type"?, "subject"?, "attribute"?,
"expected_title"?}]}` → per question: how it was read, confidence (1.0 rule / 0.8 bank / 0.6 generic / 0.3 unknown),
the article it routed to, whether it agreed with the label, what template was learned or why the label was rejected.
`python scripts/teacher_round.py batch.jsonl` runs a round: dedupe → batch → report → held-out score before/after
(`question_holdout.jsonl`, 30 questions the teacher never sees) → **gain per 100 labels**.

**Rules of an efficient round** (why it is not "thousands of questions"):
1. Label only what was unsure (confidence < 0.8) or wrong; correct answers teach nothing.
2. Labels are structured (type / subject / attribute / expected title) and verified against the index.
3. Dedupe by meaning; vary shapes, domains and styles (clean, typo, voice transcript, casual) — twenty paraphrases of
   one shape teach one thing.
4. A pattern shared by ≥5 corrections is a candidate for a hand rule (generalises further than a template); it is
   accepted only if the held-out score does not drop.
5. Stop a round when the held-out gain over the last two rounds is under 1 point; change what the teacher generates.
6. Curriculum: shapes → subjects (names, acronyms, typos, initials) → attributes/relations → multi-hop.

**Prompt for the teacher (GPT).** "Generate 60 questions a user might type to a research assistant about <domain>,
in these styles: 15 clean, 15 with typos, 15 as spoken/transcribed, 15 casual/terse. For each give the JSON
{question, type, subject, attribute} using types definition | identity | quantity | aspect | place | distance |
instances | manner | reason | yesno | pathway and attributes from this list: population, area, capital, border,
revenue, net income, debt, employees, adverse, used, mechanism, dose, half-life, deficiency, food, rda, founded,
born, died, events, history, chief executive, owner, complexity, version. Subjects must be real article titles.
Avoid shapes already covered: <paste the bank's templates>."
