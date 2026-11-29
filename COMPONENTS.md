# gramlab — the component board

`gramlab/system/` runs a text through components that each read some layers of a Document and write one. Each has a
contract, a failure value (never a guess), a benchmark with a number and a date. `System.status()` prints this table
from the code; this file is the human copy and the rules.

| component | reads → writes | contract | failure value | benchmark | value | date |
|---|---|---|---|---|---|---|
| front_end | text → sentences | tokens, UPOS/XPOS, lemmas (perceptron, 40k AMALGUM) | tag `X` | UPOS acc., GUM test, live | 0.905 | 11‑26 |
| linker | sentences → events | per verb: actor span, patient span, voice, status; clause‑structure features; no role across `: ; " ( ) —` | slot = None | link F1 GUM test, gold / live (precision) | 0.896 / 0.865 (0.930 / 0.920) | 11‑29 |
| entities | sentences, events → analysis | registry (full flat names; honorific+name = name), gender‑aware he/she, records (actor, action, patient, status, sentence; action must be a WordNet verb, not a token inside a name), mentions | pronoun without antecedent dropped | coreference GUM test; Persuasion cast | 0.549; Anne Elliot, Sir Walter Elliot, Capt. Wentworth, Charles Musgrove, Lady Russell | 11‑29 |
| context | analysis → about | ranked entities the text is about (learned scorer, scale‑free features: works on a 3,000‑sentence book) | — | title test top‑1, 4 genres; whole‑book top‑1 | 0.81/0.50/0.69/0.44; Persuasion → Sir Walter Elliot / Anne Elliot | 11‑29 |
| skeleton | analysis → skeleton | records that carry the text, in order; selected sentences | — | qualitative (Persuasion) | run 23 | 11‑28 |
| direction | analysis → direction | reversals (same participants, opposite order) and negation conflicts, within the document or against a reference | unresolved slot not compared | reversal separation, 698 held‑out queries | 0.96 (BM25 0 %, MiniLM 44 %) | 11‑27 |
| writer | skeleton, about → prose | prose from the skeleton; every sentence re‑parsed and kept only if its records are supported (strict gate); skeleton rendering as fallback | skeleton rendered as sentences | Persuasion faithfulness, writer as is → gated | 0.10 → 0.90 (23/24 chapters fall back; the 1.5B writer does not help) | 11‑29 |
| layer0 (inside entities/index) | — | WordNet sense distributions, SemCor priors | all senses kept | vs first sense | +17 | 11‑26 |

## Rules

1. One contract per component; a component states what it cannot decide instead of guessing.
2. One benchmark per component, re‑runnable by one command (`component.benchmark(...)`), logged in RESULTS.md with a date.
3. A component may replace another only if it scores at least as well on its own benchmark **and** does not lower the
   end‑to‑end numbers of the systems that use it (title test, reversal bench, SQuAD, Persuasion checks).
4. Every run records the versions it used (`doc.trace`).
5. Negative results stay in RESULTS.md next to the positive ones.

## What the system does today (one call)

`System.default(models_dir).run(text)` → sentences, events, registry + records, what the text is about, the record
skeleton and selected sentences, reversal and negation conflicts. On a six‑sentence merger note it ranks Harbor Trust and
Northfield Bank as the subject, lists the seven events with status, flags *Harbor Trust → acquire → Northfield Bank*
(sentence 5) as a reversal of sentence 2, and *bank → notify → regulator* (asserted, sentence 6) as conflicting with the
negated sentence 1. Latency ≈ 1.3 s for the first call (model load), milliseconds after.

## Also on the board (gramlab/system)

- **questions** — 18 question types with slots and an answer‑shape check; exact solvers (arithmetic, units, dates,
  counting, WordNet dictionary, word problems) answer without retrieval.
- **chat** — understand → exact → exact‑title / participants+action retrieval → first candidate with the right shape →
  evidence records → direction verdict (supported / reversed / negated) → prose or the lead sentence.
- **dense** — MiniLM int8 index over the passage store + BM25→dense rerank (`Hybrid`), run 26.
- **corpus** — ingester for arXiv / PubMed / WikiBio / Wikipedia leads → JSONL shards (run 24).
- **reader** — chapters → skeleton → writer → faithfulness gate (run 25).
- **local / app** — the same system on a laptop: CLI and a web app with component selection and tuning.

## Open components (next)

- **knowledge**: the full‑Wikipedia index is being rebuilt from two snapshots (the 2023‑11 Hub dump lacks major
  articles); dense index rebuilt on it.
- **linker precision** is the ceiling for the skeleton and the writer (live 0.854 F1; passives 0.78).
- **entities**: nominal → name linking ("the bank" → Northfield Bank), status on refused/failed events.
- **memory**: HRR scratchpad per context for partial probes (run 22), behind the key index.

## Your own material (`gramlab/system/library.py`)

`python -m gramlab.system.local add --title "Magnesium" --wiki` · `add --url https://en.wikipedia.org/wiki/Potassium` ·
`add --title "Notes" --file notes.txt` · `library` · `forget --title X`; in the app: the **My material** tab
(fetch by Wikipedia title/URL, or paste text). Documents are kept in full in `<data>/user/docs.jsonl`; the personal
shard `bm25_user/` (sentence-aligned ~100-word passages) is rebuilt in seconds and reloaded on the next question, and
is searched beside the general index and the domain shards with a slight preference. No retraining: the tagger,
linker and typer are treebank-trained; facts and records are read from the new text at question time.
