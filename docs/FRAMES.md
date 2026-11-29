# Frames — inspection dossiers

A frame is an ordered set of slots. Each slot: the questions that fill it, the relation shapes it accepts, whether a
number (with unit) and a date are required, and a cue regex when the slot is about a *kind* of statement. The
engine (`gramlab/system/frames.py`, `POST /api/inspect`, `python -m gramlab.system.frames asset "X"`) runs the
questions through synthesis, keeps the matching facts, and writes a dossier: slots filled with sources, **trends**
(same metric at several dates → direction; one point → "no trend"), a dated **timeline** across slots, **claims vs
numbers** (a superlative without a supporting number is flagged, not believed), the explicit **missing** list, and a
**confidence** line that is provenance, not opinion: slots filled, numbers dated, facts from tier-1 sources.

## asset
identity · business conditions (revenue, margins, growth, market share; numbers with dates) · financial conditions
(debt, cash, valuation multiples, rating) · dependencies (supplier / customer / product / geography concentration) ·
environment (regulation, rates, inflation, FX, supply chain; pathway questions) · expectations (guidance, forecast —
hedges kept; cue: expect/forecast/guidance/will) · bubble indicators (derived only: valuation vs own history and peers,
index concentration, leverage, narrative density) · human factor (founder/CEO/owner statements by others, tenure,
control structure, departures — events with dates, no judgments) · other (litigation, sanctions, recalls; cue words).

## drug
identity · indications · mechanism · adverse effects · cautions and interactions · dosing and kinetics.

## food
identity · composition (contains / rich in, mg per 100 g) · effects (pathway to body systems) · cautions.

## Rules
- a number counts only with a unit; where the slot says so, also with a date; two values for one metric are shown
  with their dates, never averaged;
- a slot filled only from tier-3 sources is marked unconfirmed; tiers are recorded at ingest (filing/regulator/series
  1, encyclopaedia/leaflet 2, news 3) — today every passage is encyclopaedic;
- derived indicators show their inputs; the frame never emits a verdict;
- "missing: …" is part of the output: it is the data order for the next session.

## Still to add (needs data)
peers and base rates (sector medians from the finance shard), narrative density (mentions per unit of fundamentals
over time, counted on the corpus), capital structure and cash quality (SEC filings), scenario slots over series
data (FRED/World Bank), recency per fact (ingest date).
