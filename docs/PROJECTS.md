# Projects — a permanent, focused collector that learns relevance

Collect tab → name + seed phrases ("new york real estate - nyc housing - inheritance tax rates 2026 - taxes new york")
→ **start**. While the app runs and the project is on, a background loop takes one step every few seconds:

1. **Find.** Wikipedia search for each seed (later: seed + the heaviest learned terms) → candidates.
2. **Judge.** The candidate page is fetched (any allowed domain; Wikipedia through its API) and scored against the
   project vocabulary: seed words (bigrams such as "real estate" weigh most) + distinctive words of accepted pages
   (small weights, capped) − words of rejected pages. Score ≥ threshold (0.18 default) → accepted.
3. **Keep.** Accepted pages are records of the project's own data module (`<data>/modules/<project>/`): tier 2 for
   Wikipedia, 1 for statistics / government / central-bank / regulator sites, 3 for the rest; the shard is rebuilt
   every five pages and mounted live, so chat, synthesis, charts and indicator sheets read it at once.
4. **Expand.** The accepted article's outgoing links and its external references on allowed domains join the queue,
   ranked by the gate; learned terms become new searches when the queue runs dry.

Politeness and scope: one request per domain per `delay` seconds (10 default), robots.txt honoured, nothing fetched
twice, only allowed domains (Wikipedia + BLS, Census, BEA, FRED, Federal Reserve, IRS, NY tax, nyc.gov, SEC, FHFA, HUD,
World Bank, IMF, OECD, ECB, ONS, HK C&SD, NIH, FDA, CDC, WHO, NBER … — add your own in the create box), `max_pages`
(400 default) then it switches itself off.

Learning is visible: the learned terms and the against-terms are shown per project; 👍/👎 on a found page moves them
(👎 also removes the page); a rejected page never turns the seed words against the topic; right-click any path link
under an answer to add it as a seed. Files: `<data>/projects/<name>/project.json` (state + vocabulary),
`frontier.jsonl` (queue), `visited.jsonl` (every verdict with its score).

CLI-free control via API: `POST /api/projects {"action": "create|start|stop|step|feedback|add_seed|build|list", …}`.

## Links you insert by hand
A URL given with a taught fact, or in *Library → Fetch & add*, now teaches three things at once: the page is
stored and searchable (as before); the question you were asking is remembered → that question reads this page next
time (and two such questions make a subject rule); and, if you pick a project in the selector next to the URL, the
page is a labelled example for it — vocabulary learned with full weight, the page kept as a tier-1/2/3 record, and
its links and references queued. You are the gate for pages you add by hand; the project's gate applies to what it
finds from there.

## Duplicates
Highly ranked sources arrive first and are copied everywhere (mirrors, syndicated releases, the same statistic on ten
pages), so three guards run before anything is stored:
- **one address per page** — URLs are canonicalised (scheme, www./m./amp, tracking parameters, fragments, slashes);
- **novelty** — a page whose 6-word shingles are ≥70% already in the project (or in your library for hand-added
  pages) is not stored again: it is recorded as a *confirmation* of the record it overlaps (`also` addresses), and it
  does not reinforce the vocabulary;
- **independent support** — in synthesis, the same sentence word for word across articles counts as one source;
  copies are listed as mirrors, so "agreed across sources" means different texts agree, not that a text was copied.

## Hard rules (added after the first real run)
Two fields on the create box, re-applied by *re-judge*: **exclude** — a page containing any of these phrases is
dropped before scoring (school district, village, hamlet, strike, election); **must mention** — at least one of these
phrases must appear (New York City, Manhattan, Brooklyn, Queens, Bronx, Staten Island). The first run without them
ended with Long Island villages and school districts: their articles do state median home values and property-tax
rates, so the scoring gate counted them as housing + taxes + New York.

## Backups

Everything the system produces itself — `modules/` (collected and uploaded records), `projects/` (collector state),
`user/` (facts taught in chat, library, feedback, query memory), `modules.json`, `models/summarizer*.pkl` — is
snapshotted into `gramlab-data\backups\gramlab-data-<date>-<time>[-label].zip`: automatically at each start of the
collector and every 6 hours while it runs, and on demand (Collect tab → Back up now, or `POST /api/backup
{"action":"create","label":"…"}`). The newest 12 are kept; a label containing `keep` is never pruned. **Restore**
(button, or `{"action":"restore","name":…}`) snapshots the current state as `-before-restore`, puts the snapshot's
folders back, rebuilds the module shards from the restored records and remounts them. `{"action":"copy","to":"D:\\"}`
copies the newest snapshot to another folder. The downloaded indexes (bm25*, dense, wordnet) are not part of a
snapshot; `gramlab-refresh.bat` brings them back from Kaggle.

## Candidate priors from the local index (Dec 13)

Before a fetch slot is spent on a Wikipedia candidate, its lead is read from the local index and judged by the same
gate as a fetched page (`prior`). Off-topic leads are not queued at all ("Cell wall", "1948 House elections"); leads
whose title says nothing but whose opening carries two topic phrases are queued ("Byte-pair encoding"). The title rule
ignores place and common words (United States, national, city), so a seed like "monetary policy of the United States"
no longer admits every "United States …" title. The queue is pruned of zero-prior off-topic leftovers on each tick;
the prune is logged. Candidates that come from a search are always kept.

## Pace on Wikipedia (measured 2026-12-29)
One article every 5 seconds brought a refusal (HTTP 429) after about 10 requests and a pause of 2 to 3 minutes: 2.4 articles a minute in all, and the pause
always fell on the same lists. With `delay` 7 there were no refusals in ten minutes and 4.7 a minute, spread evenly. Topic collectors with an empty queue keep
searching and use up requests: switch them off when they are done.
