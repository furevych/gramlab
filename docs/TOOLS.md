# Tools that work together, and the board between them
`gramlab/system/workboard.py`, `<data>/board/board.sqlite`, Training tab "Work board", `POST /api/board`.

| Tool | Takes | Leaves | Where |
|---|---|---|---|
| Examiner (`gym.py`) | "ask again" | "read" an article, "find" an article for a question; whether it helped | laptop |
| Collector (`workboard.collect`, reading list `asked-for`) | "read", "find" | whole articles; "ask again" | laptop |
| Deep library (`notebooks/gramlab-deep.ipynb`) | page views, the articles asked for | `bm25_deep` | Kaggle, CPU |
| Trainer | wrong article, wrong sentence | reader and picker | to come |
| Gatekeeper (`gate.py`) | a finished `gramlab-deep` run | the library kept or switched off, after the exam | laptop, looks every 6 hours |

## Rules
- Tools never call each other. If one stops, its tasks are free again after an hour.
- **Exam questions (400 + 100) never leave a task.** `tests/test_workboard.py` checks it, and that no practice question is an exam question.
- Truth comes from outside: known answers, exact solvers, what really happened. No tool trains on gramlab's own answers.
- Your own chat questions without a good answer come first, only when "read Wikipedia online" is on, never a question about yourself.
- Three failed tries end a task; a missing connection or a pause Wikipedia asks for does not count.
- Every article that comes is judged: the questions that asked for it are asked again, and the board counts how many are right now.

## Why (2026-12-31)
10,000 practice questions, newest result each: right 30%, answer nowhere in the library 41%, wrong sentence 19%, wrong article 10%. The main index holds introductions only.

## The gatekeeper
Looks at Kaggle with the Kaggle program and sign-in of this computer, downloads a finished library, checks it, mounts it, and asks for the exam. Kept when at least 4 more of the 400 exam
questions are right offline and sure mistakes do not grow by more than 3 points; otherwise a file `OFF` in its folder switches it off and the old one comes back. By hand: Training tab, "Look now".
`tests/test_gate.py`

## First result (2026-12-31)
The first deep library (293,382 articles, 2.9M passages) changed nothing: 138 -> 138 of 400 offline, 149 -> 144 online. The gatekeeper switched it off. See RESULTS.md. No more automation until the choosing of the answer is better.

## The library is used after all (2027-01-01)
Mixed into the main search it changed nothing; asked separately, with more passages for the picker to choose from (`gramlab/system/reading.py`, setting in `<data>/board/reading.json`), the exam rose from 140 to 151 of 400 offline without more sure mistakes. The file `OFF` in the library's folder stays: it only means "not in the main search".
