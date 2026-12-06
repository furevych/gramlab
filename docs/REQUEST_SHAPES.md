# Request shapes — what people ask an assistant, and what this system does with each

The inventory below is the set of request shapes that cover most of what people type into an AI assistant (drawn
from published query logs and assistant usage studies: information lookup, explanation, comparison, lists, how-to,
numbers and trends, time, summaries, relations, conversions, recommendations, generation). Each shape is mapped to a
question type the parser produces and to the answer path. The point of keeping this table is scale: every new corpus
or module must still answer these shapes, and `scripts/eval_summarizer.py` / the question holdout measure them.

Legend — **answers**: a sourced answer exists · **partial**: answered when the data holds it · **named**: the
system says what it cannot do and answers the factual residue.

| # | Shape (examples) | Parsed as | Answer path | Status |
|---|---|---|---|---|
| 1 | what is X · define X · tell me about X | definition / dictionary | exact title → lead; WordNet gloss | answers |
| 2 | who is / was X | identity | biography article, prominence rule | answers |
| 3 | when did X happen · when was X founded | time | sentence with year + event verb | answers |
| 4 | where is X · capital of X | place | attribute sentence in X's article | answers |
| 5 | how many / how much X · population of X · revenue of X | quantity | attribute passage with a number, latest year wins | answers |
| 6 | explain X · explain how X works · explain X in simple terms / like I'm five | definition/manner + intent explain, style | article answer + traceable summary (shorter sentences for a style) | answers |
| 7 | why does / did X … | reason | causal-cue passage | partial |
| 8 | how does X work · how does X affect Y | manner / mechanism | passage with X and the verb | partial |
| 9 | difference between X and Y · X vs Y · compare X and Y · which is better, X or Y | compare | both definitions, common ground, contrast sentences; senses matched to each other | answers |
| 10 | pros and cons / advantages / disadvantages / risks of X | aspect + alternatives | sentences in X's article with any cue (advantage, benefit, drawback, risk) | partial |
| 11 | types / kinds of X · causes / effects / uses / symptoms of X | aspect + alternatives | same | partial |
| 12 | examples of X · list of X · make a list of X | instances | articles whose lead says "is a X" | answers |
| 13 | what foods are rich in X · X known for | aspect (food / known for) | sentences with the cue | partial |
| 14 | how to X · steps to X · what should I do if X | manner (procedure) | passage with the action; no invented steps | partial |
| 15 | how has X changed since YYYY · X over the last N years · analyze X Y increasing | trend | dated numbers from every shard, direction, points with sources; dated sentences as fallback | answers |
| 16 | history / timeline of X | trend (history) | dated sentences of X's article by year | partial |
| 17 | what happened in YYYY | aspect events | year article + "<year> in …" articles | answers |
| 18 | summarize X · overview of X · key facts about X | definition + intent summarize | article + top-k sentences by the trained scorer | answers |
| 19 | summarize this text (pasted) | — | Analyze text → Summarize a text (frames / condensed / extract) | answers |
| 20 | who founded X · who is the CEO of X · what borders X · side effects of X · X used for | agent / aspect | relation records, attribute sentences | answers |
| 21 | does X interact with Y · is X safe · can I take X with Y | yesno | record (X, V, Y), reversal, negation | partial |
| 22 | convert 5 miles to km · how many grams in a pound · 15% of 240 | conversion / arithmetic | exact solvers | answers |
| 23 | what is the best X for Y · should I buy/invest in X · recommend X | out_of_scope (recommendation) | says it does not advise; shows what it holds on X | named |
| 24 | write / draft / generate an email, poem, post | out_of_scope (generation) | says it does not write; points to the factual shapes | named |
| 25 | translate X to Y | out_of_scope (translation) | says it does not translate | named |

How a shape is taught: a rule in `questions.py` (regex → Question type, subject, attribute, extra), a template in the
question bank (`data/question_bank.jsonl`, typo-tolerant), and when the answer needs a new path, a method in
`chat.py` (compare, trend, explain, out_of_scope). The holdout (`question_holdout.jsonl`) keeps the old shapes from
regressing when new ones are added; `/api/feedback kind=parse` lets a user correct a reading and the bank learns the
corrected template.

Shapes deliberately outside the design: open-ended conversation, opinions, creative writing, code generation,
real-time data (news, prices today), personal advice. The system names these rather than imitating them.
