# Synthesis across articles — rules for what matters

Draft, 2026-11-29. Written against a five-source metformin demo (MedlinePlus, Drugs.com, NHS, StatPearls, Wikipedia)
and a local full-Wikipedia index. Every rule is testable on the board's own outputs; nothing here depends on a
language model.

The question the rules answer: given N passages from different articles, **which statements deserve to be in the
answer, in what order, and with what confidence?**

## 0. Units

- A **statement** is a typed relation with a subject: `(subject, relation, object)` plus polarity (asserted / negated),
  certainty (from hedges), the source title and the sentence it came from. Two producers make statements:
  - verb records from the Linker/Entities (`Curie → discover → polonium`) — narrative text;
  - typed facts from pattern families (`is_a`, `class`, `treats`, `mechanism`, `causes`, `caution`, `alias`,
    `number`) — descriptive text, which is most of an encyclopaedia and all of a drug leaflet.
- A **source** is one article (title). Several passages of the same article are one source.
- A **cluster** is the set of statements that say the same thing after normalisation (rule 2).

## 1. Relevance gate (before counting anything)

1.1 A passage votes only if the question's subject is one of its main entities (ContextEstimator top-k) **or** the
    passage is the lead of the article titled like the subject. A passage that merely mentions the subject once
    does not vote. (Failure this rule prevents: "Side Effects (2013 film)" answering "side effects of metformin".)

1.2 Articles that are namesakes of the subject are not sources for it: a title with a disambiguator in parentheses
    (`Einstein (song)`), or whose lead's head noun is a work (film, album, novel, series, band, song, game, company)
    when the subject is a person or a substance. Decide from the title plus the lead's head noun, never from the
    body.

1.3 For a subject with an article of its own, that article's lead is always read, first, and is the reference for
    the subject's class (`is_a`): other sources' `is_a` statements that contradict it are kept but ranked after it.

## 2. Normalisation (what counts as "the same statement")

2.1 Objects are compared in canonical form: lowercase, determiners and parentheticals removed, British/American
    spelling folded (`diarrhoea`→`diarrhea`), a short domain synonym table (`wind`→`flatulence`,
    `sugar`→`glucose`, `mellitus`→∅), and head-noun equivalence for a few generic heads
    (`problems` ≈ `disease` ≈ `issues` ≈ `impairment`).

2.2 Containment merges: `type 2 (noninsulin-dependent) diabetes` ⊂ `type 2 diabetes`; `won the Nobel Prize` absorbs
    `won prize`. The shorter canonical form is the cluster's label; the most frequent written form is shown.

2.3 Lists are expanded before comparison: one sentence listing six side effects yields six statements, each with
    the sentence's certainty. A shared head is distributed over a split coordination when the parts lack a head
    (`liver or kidney problems` → `liver problems`, `kidney problems`).

2.4 Subject aliases: a bare surname, a first name, or a brand name (`Glucophage`) found by the `alias` relation or by
    the Entities registry maps to the subject.

## 3. Support and credibility

3.1 **Support** = number of distinct sources in the cluster. It is the primary rank key. One article repeating
    itself adds nothing.

3.2 **Source tier**, a multiplier on support: the subject's own article 2.0; other encyclopaedia articles 1.0;
    scientific abstracts (PubMed/arXiv) 1.3 for mechanism/number statements and 0.8 for everyday claims; patient
    leaflets 1.2 for `causes`/`caution`, 0.8 for mechanism. Tiers are a property of the corpus the passage came
    from, recorded at ingest, never guessed from the text.

3.3 **Certainty** from hedges in the sentence: `rarely`, `in rare cases` 0.3; `may`, `can`, `might` 0.6;
    unmarked 1.0; `commonly`, `usually`, `often` 0.9. A cluster's certainty is the mean over its statements. Certainty
    never removes a statement; it labels it (`(rare)`, `(sometimes)`).

3.4 **Polarity**: a cluster containing both asserted and negated statements is *disputed* and is shown as such
    with both sources — never silently resolved by majority.

3.5 **Numbers**: two sources giving different values for the same attribute are shown side by side with their
    sources and, when available, their dates; a range stated by one source is one value. A number without an
    attribute word within 80 characters is dropped.

3.6 **Recency** (when the corpus records it): for numbers and for `treats`/`caution`, the newer source ranks first
    among equals; for history it does not matter.

## 4. Importance (what goes first)

score = support × tier × informativeness × aboutness, where

4.1 **Informativeness** by relation and verb: `mechanism`, `causes`, `treats`, `caution`, specific verbs
    (discover, found, win, invent, publish) 1.0; `is_a`, `class`, `alias` 0.6; weak verbs (be, have, include, make,
    use, say) 0.35.

4.2 **Aboutness**: the subject's share of the passage's salience (ContextEstimator), 0.5 + score. A statement about the
    subject from a passage *about* the subject outranks the same statement from a passage about something else.

4.3 **Position**: a statement from a lead sentence ×1.5; from the first passage of an article ×1.2.

4.4 **Specificity**: an object with ≥2 content words beats a one-word generic (`side effects`, `condition`,
    `effects`, `symptoms`, `people`, `patients` are dropped as objects altogether).

4.5 Ties: alphabetical by object, so the output is stable between runs.

## 5. Coverage (what makes an answer complete)

5.1 For a **definition / identity** question: `is_a` and `class` first, then the top statements by score, then
    `alias`. For a **drug or treatment**: is_a → class → used for → works by → may cause (common, then rare) →
    caution → numbers. For a **person**: is_a, then verb records by score, then dates. For a **place**: is_a,
    numbers (population, area), then verb records.

5.2 At most 8 statements per relation, at most 3 sources named per statement; the rest are counted ("+4 more").

5.3 Single-source statements are shown after multi-source ones under their own heading and never mixed with them.

5.4 Every rendered sentence names its sources. A statement that cannot be traced to a sentence is not rendered.

## 6. What the rules refuse to do

- infer a statement nobody made (no "therefore", no filling gaps between sources);
- resolve a dispute by vote — it is reported;
- promote a single-source claim because it is interesting;
- use a passage that fails the relevance gate, however high its retrieval score.

## 7. Open items, in priority order

1. Coordination in the linker (`polonium and radium` → two records) — the biggest single loss of support counts.
2. Shared-head distribution in lists (2.3).
3. Source tier and recency fields in the passage store (3.2, 3.6) — needs the ingester to write them.
4. ContextEstimator score per passage exposed to the synthesizer (1.1, 4.2) — currently graph salience.
5. Evaluation set: 30 subjects × (expected statements with sources) to measure precision and support recall.

## 8. Pathway questions — "how does X affect Y"

The procedure, each step a fact with a source (implemented in `gramlab/system/synth.py`, `Pathfinder`):

1. **General knowledge of X**: facts from X's own article (all indexed passages) and from passages about X —
   `is_a`, `class`, `affects` (regulates / inhibits / required for / cofactor for / found in …, verb kept and
   grouped into classes), `causes`, `deficiency causes`.
2. **Related systems**: the objects of X's `affects` / `mechanism` / `causes` facts that have an article of their own
   (NMDA receptor, sodium-potassium pump, calcium channel …) — at most 8, by support.
3. **Specific path**: for each intermediate Z, facts about Z whose object or sentence names the target Y (Y expanded
   by a small body-system vocabulary: nervous → neuron, synaptic, nerve, brain …). A path is `X —r1→ Z —r2→ Y`.
4. **Answer**: direct statements X→Y first (rare), then paths ranked by the weaker hop's support, each hop with its
   source; then what was read and which intermediates were tried, so a missing path is visibly a data gap.

Rules that keep it honest: a clause split off a sentence inherits that sentence's subject (never the default);
facts about an intermediate count only from its own article or sentences that name it; generic words (system,
body, human) never match a target; "X deficiency causes" is filed under the deficiency, not under X.

## 9. The scan loop

`gramlab/system/scan.py` (also `POST /api/scan`): 12 fixed questions with checkable expectations (exact article
title, `relation:object` facts, forbidden objects, minimum support). Each run appends a scorecard line to
`gramlab-data/scan_log.jsonl` with the git revision. A row that fails because the article is absent from the index is
marked `DATA` and goes to the data queue (full-text shard, Wikidata, PubMed); a row that fails with the article present
is a rules problem. A change is accepted when no untargeted row gets worse. Baseline 2026-11-29 14:52 (lead-only
index): article-right 0.82 (substring; 0.6 on the exact-title check), fact recall 0.17, junk 2, 60 s.

## 10. Learning from chat (gramlab/system/learn.py)
Three things a conversation may change, each behind a gate; nothing is retrained and nothing changes silently.
- **Relevance.** 👍 or "this one" stores *question → article* (`user/query_memory.json`); the same question is then
  answered from that article, labelled "learned: …". Two different questions about the same subject agreeing promote
  a *subject → article* rule ("kennedy" → John F. Kennedy) that generalises across question forms. 👎 on a learned
  answer unlearns it. No wider generalisation happens automatically.
- **Facts.** A sentence typed in chat enters the shard `bm25_chat` (tier 3; tier 2 when a passage in the index
  supports it or a source URL is given) only if it is one declarative sentence that names its subject, carries a
  known relation verb or a number with unit/year, has no first-person hedge, and does not contradict an accepted
  fact about the same subject and relation unless it is later-dated (then it supersedes; the old line is kept,
  marked). Accepted facts appear in synthesis and frames with their tier and date like any other source.
- **Rules.** A question shape the parser missed is a rule candidate for a person; it becomes code only after the
  12-question scan agrees. The append-only `user/feedback.jsonl` is the record and, later, the reranker's training set.
- **Sources.** A fact taught with a URL fetches the page (any site; Wikipedia through its API; PDFs through pdftotext),
  stores its readable text in the personal shard with the URL, and checks the fact against it: all content words and
  every number must be on the page → *verified by source*, tier 1. Words there but a different figure → rejected with
  the reason (confirm stores it as *stated*, tier 3). "My material → Fetch & add" takes any URL the same way.

## 11. Summarizing a free text (Analyze text → Summarize a text)

The trained scorer learned what a Wikipedia lead keeps: first sentence, definitions, numbers. An essay is built the
other way round — vague opener, evidence in the middle, claim at the end — so a free text is summarized by role:

- **claim**: the sentence most connected to all the others (TextRank centrality over idf-weighted overlap) that
  carries a claim cue (*I realized, this makes, it isn't just … it's about, therefore*), with a bonus for the last
  paragraph; a claim that opens with a pronoun pulls in the sentence before it.
- **support**: specific sentences (numbers, named things, rare words) that share the claim's vocabulary, non-redundant.
- **vague** openers (*a very particular asset, until now, something*) are penalized, not rewarded.
- Genre is decided by the first-person rate (≥ 25 % of sentences → essay) or a claim cue in the last three sentences;
  expository text keeps the article-style weights.
- Every pick shows centrality, specificity, cues and the penalty it took, so a wrong pick can be read and corrected.

### 11a. Condensing (added Dec 5)

Selection alone copies sentences; the condensed summary rewrites the chosen ones with rules, never generation:
ellipses and dashes → commas; discourse openers (*But, Actually, Instead*), fillers (*that's been on my mind*), hedges
(*I think, maybe, to me*) and intensifiers (*very, beautifully, profoundly*) dropped — but not meaning-bearing words
(*just, even*); questions → clauses (*Is it concerning when…?* → *the question is whether it is concerning when…*);
first person → *the author* (*I don't believe X* → *the author does not believe X*; *The idea that X sounds fair to
me* → *the author accepts that X*). A negated claim takes the contrast that follows it (*I don't believe X. But Y…*);
a short first line that is a question becomes the topic. Bare opinions (*I don't believe AI will kill us*) are not
evidence, so they are demoted as support; a question in the body and the sentence answering it (*depends on*) are
promoted. Every rewrite is listed under "how it was made" with the rules that produced it.

## 12. Compare and sense-by-context (Dec 5)

- **Compare** ("what is the difference between X and Y", "X vs Y", "compare X and Y", "how does X differ from Y"):
  each side gets its own article; the two senses are chosen *to fit each other* — among each side's candidates (exact
  title, acronym expansions, namesakes) the pair whose leads share the most content words wins, with the thing itself
  preferred over a namesake (RAM/ROM → the two kinds of computer memory, not a poet and an album). The answer gives
  both lead sentences, the common ground (shared words of the two is-a heads: "artificial intelligence"), and
  contrast sentences — from either article, or from a third article that mentions both with a contrast cue
  (unlike, whereas, differs, compared to…). When none exists it says so instead of inventing one.
- **Sense by context** ("nlp in psychology", "mercury in astronomy"): the candidate whose lead has the most words of
  the context's stem family (psycho- matches psychotherapy, psychological) wins; the runner-up is named in the why.
- Known limit: the main index keeps one lead passage per article, so body-level contrasts come only from the domain
  shards (which store sections) or from third articles.

## 13. Argument frames (Dec 6) — `argframes.py`

For an essay the summary is built from the roles its sentences play, each role found by cue patterns:
*thesis* (the claim sentences of §11), *concession* ("that's great", "sounds fair", "admittedly" — a bare "that's
great" takes the sentence it reacts to), *condition* ("depends on", "as long as", "if …, then"), *contrast* (a "But …"
or a conditional question with a concern word: "If we are talking about X… how do you verify Y?" → "But for X, the
open question is how to verify Y"), *evidence* (a number or a date). One sentence per role, none reused, none too
close to an already used one (word-overlap > 0.35), announcements skipped ("But here's my concern."). Each is
compressed with the §11a rules and set into a fixed frame:

> The author argues that ⟨thesis⟩. They concede that ⟨concession⟩. It depends on ⟨condition⟩. But ⟨contrast⟩. Evidence: ⟨evidence⟩.

A negated thesis ("does not believe X. Y, that might be") becomes "the danger is not X but Y". Every slot shows its
source sentence(s) and rules. Evaluation: `scripts/eval_summarizer.py` scores lead-3 / extract / condensed / frames
against human summaries in `data/essays/essays.jsonl` (3 seed essays, add your own): ROUGE-1 0.34 / 0.40 / 0.40 / 0.44,
ROUGE-2 0.12 / 0.17 / 0.19 / 0.20. The frames mode is the default for essays in Analyze text → Summarize a text.

## 14. Trend questions (Dec 6)

"analyze new york rent price increasing over last 5 years", "how has nvidia revenue changed since 2019", "inflation
trend in spain over the past decade" → type **trend**: the phrase is split into subject + metric (longest
article-titled prefix, or the first metric word: rent, price, revenue, population, inflation, unemployment…), the
period is read from "last N years / since YYYY / past decade". Dated numbers about the pair are gathered from **every**
passage in the index that names the subject and the metric (not only the subject's own article — the rent figures
live in *Rent regulation in New York* and the collected pages), filtered to the period relative to the latest year the
index holds, and reported per metric: direction first → last value, each point with its sentence and source, plus a
"chart" action. With no numbers, the dated sentences naming subject and metric are listed by year. A trailing phrase
("over last years") can no longer be mistaken for a title — the old answer *Last Year (Lucie Silvas song)* was that.
