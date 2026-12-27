# Data modules

A data module is an external collection — a folder on a flash drive, a share, a project directory — that the app
scans, indexes into its own shard and reads with the options you set. No retraining: the grammar components are
treebank-trained; a module is text to index, and facts/records are read from it at question time.

## Folder layout
```
my-module/
  module.json          manifest (optional; generated with defaults on first scan — edit it)
  *.txt, *.md          one document per file; title = first "# heading" or the file name
  *.jsonl              one document per line: {"title": …, "text": …, "source": …, "date": …}
  *.csv                columns title,text[,source,date]
  *.html               tags stripped; <title>/<h1> as title
  sub/…                subfolders are walked (depth ≤ 4); a subfolder with its own module.json is a separate module
```
## module.json
```json
{"name": "cardiology-notes", "domain": "medical", "tier": 1, "weight": 1.3, "language": "en",
 "chunk_words": 100, "date": "2026-11", "notes": "internal guidelines, reviewed", "enabled": true}
```
- **tier** — credibility (rule 3.2 of the synthesis rules): 1 filings / regulators / papers / your reviewed material,
  2 encyclopaedia, 3 news / unreviewed. Flows into dossiers ("unconfirmed" when only tier 3) and fact ranking.
- **weight** — retrieval preference (1.0 neutral; Wikipedia domain shards use 1.15, your library 1.3).
- **domain** — general | medical | chemfood | finance | it (which frame vocabulary and question sets apply).
- **chunk_words** — passage window; 100 for prose, 60 for notes/tables, 200 for long analytical text.
- **enabled** — switch the module in or out without deleting its shard.

## Operations
App → **Library** tab → Collections: scan a folder (registers + indexes every module in it), then per module: enabled,
domain, tier, weight, chunk, rebuild, remove. CLI:
```
python -m gramlab.system.local modules scan E:\research
python -m gramlab.system.local modules list
python -m gramlab.system.local modules set cardiology-notes --tier 1 --weight 1.4 --enabled 1
python -m gramlab.system.local modules build cardiology-notes
python -m gramlab.system.local modules remove cardiology-notes
```
The shard lives in `<data>/bm25_mod_<name>/`; the registry in `<data>/modules.json`. The source folder can be
unplugged after the build; rebuild needs it again. Enabled modules are mounted beside the general index and the
Wikipedia shards at the next question (no restart).

## How a module takes part
Retrieval (its weight), synthesis (support counts it as a source; its tier labels the statement), pathways and
frames (tier → confidence line), instances-of-a-class questions (its leads count), the scan loop (add a module's
questions to the per-domain set). A module written as `title / text` records with dates is the best shape for
numbers: metric – value – unit – date facts are read from such lines directly.

## Upload from the app
Library → Collections → *Upload zip / jsonl*: a zip holding one or several module folders (each with its `.jsonl` and
`module.json`, exactly as the collector delivers them) or a single `.jsonl`. The file is unpacked under
`<data>/modules/`, scanned (same checks as a folder scan), indexed and mounted on the running index — no restart.
Switching a module off/on or changing its tier also takes effect at once. API: `POST /api/modules`
`{"action":"upload","filename":"x.zip","data_b64":"…"}`.
