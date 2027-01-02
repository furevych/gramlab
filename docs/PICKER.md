# The article picker

A small trained model (MiniLM, 23 MB, 8-bit, runs on the processor) that reads a question together with a passage and scores
how well the passage answers it. It never writes text: it only chooses among passages and sentences that exist in the index.

- Training: `notebooks/gramlab-article-picker.ipynb` on Kaggle, from `candidates.jsonl` (Training tab → export). 2,993 questions.
- On 375 unseen questions the right passage is first in 34.4% (search), 64.0% (original model), 70.1% (trained).
- Use: `gramlab/system/rerank.py`, `Chat.read_picked`: ~20 passages → three best → best sentence.
- Whole chat on 169 exam questions whose answer is among the 20 passages (small test index): right 35.5% → 52.7%, confidently
  wrong 47.9% → 19.5%. Over all 400 exam questions the figures are lower, because for most the answer is not among the 20.
- A sentence is stated without a warning from score 4 (`Chat.SURE`) and only if it holds the kind of thing asked for.
- Install: put `reranker.zip` into Downloads or the data folder and restart. It is accepted only if it beat the original.
- Base model Apache-2.0, trained by its authors on MS MARCO, which has its own terms: check them before commercial use.

## Taught by a large model (2027-01-01)
`notebooks/gramlab-picker-2.ipynb`: bge-reranker-v2-m3 orders 720,000 passages for 30,000 questions, MiniLM-L6 learns that order. Same size and speed. Fetched with the laptop's own Kaggle sign-in (`rerank.fetch`); the former one stays in
`models/reranker-old` and comes back with POST /api/gym {"action":"picker","which":"old"}. Its scores need the limit 18 (`reading.json`). Exam: RESULTS.md, 2027-01-02.

## The answer is weighed (2 January 2027)

Of the ten passages that are read, not simply the highest score wins: `choose.py` adds whether other passages and other articles say the same words, whether the answer only
repeats the question, and where the passage comes from. Learned on the 1,000 practice questions, each fifth part tried with weights from the other four (five times):

| | right |
|---|---|
| highest score | 25.6% |
| weighed | 27.6% (+2.0, 95% range +0.6 to +3.5; 40 won, 20 lost) |
| small trees on the same signs | 26.4% |

With 100 confident mistakes there are 75 confident right answers instead of 65. No extra passages are read, so it costs no time. Setting `choose: 1`, limit 2.85; the exam decides.
