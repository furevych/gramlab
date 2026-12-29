# Reading: whole articles and the answer reader

**Live reading** (`live.py`). When the computer is online, Wikipedia's own search names three articles for the question; they and the two best local
articles are read in full. Kept in `<data>/user/live/articles.sqlite`. One request at a time. The words of the question go to Wikipedia; questions about
yourself ("my", "should I") never do. Switch: "read Wikipedia online" beside the chat.

**Answer reader** (`reader.py`, `notebooks/gramlab-answer-reader.ipynb`). A 33-million-parameter model that marks the exact words that answer a question in a
passage, or says there is no answer. It writes nothing. Trained on Kaggle's free GPU; `reader.zip` in Downloads is installed at the next start.

**Two exam lines** per version: offline (only what is stored) and online (live reading allowed). Compare like with like.

Why: of 10,000 practice questions 27% were right, 20% had the right article but the wrong sentence, 11% the wrong article, and for 42% the stored text had no
answer, often because only the beginning of the right article is stored. 4,700 more articles in a day had not moved the exam score (28.0-29.0%).

**Round 2** (`notebooks/gramlab-answer-reader-2.ipynb`): whole Natural Questions pages (the marked passage against the most similar ones of the same page) and a
larger teacher (BERT large, CC BY 4.0) whose scores the small model learns from. It is compared with round 1, and installed only if it is clearly better.
