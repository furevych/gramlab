# Tools that work together, and the board between them
`gramlab/system/workboard.py`, `<data>/board/board.sqlite`, Training tab "Work board", `POST /api/board`.

| Tool | Takes | Leaves | Where |
|---|---|---|---|
| Examiner (`gym.py`) | "ask again" | "read" an article, "find" an article for a question; whether it helped | laptop |
| Collector (`workboard.collect`, reading list `asked-for`) | "read", "find" | whole articles; "ask again" | laptop |
| Deep library (`notebooks/gramlab-deep.ipynb`) | page views, the articles asked for | `bm25_deep` | Kaggle, CPU |
| Trainer | wrong article, wrong sentence | reader and picker | to come |
| Gatekeeper | a new library or model | installed, or put back | to come |

## Rules
- Tools never call each other. If one stops, its tasks are free again after an hour.
- **Exam questions (400 + 100) never leave a task.** `tests/test_workboard.py` checks it, and that no practice question is an exam question.
- Truth comes from outside: known answers, exact solvers, what really happened. No tool trains on gramlab's own answers.
- Your own chat questions without a good answer come first, only when "read Wikipedia online" is on, never a question about yourself.
- Three failed tries end a task; a missing connection or a pause Wikipedia asks for does not count.
- Every article that comes is judged: the questions that asked for it are asked again, and the board counts how many are right now.

## Why (2026-12-31)
10,000 practice questions, newest result each: right 30%, answer nowhere in the library 41%, wrong sentence 19%, wrong article 10%. The main index holds introductions only.
