"""Frames: an inspection is an ordered set of slots; each slot names the questions that fill it, the shape of an
acceptable answer, and the source tier that counts. The output is a dossier: every slot filled (with sources) or
explicitly empty. No verdicts — the empty slots are the most useful line, they say which data to add next.

    python -m gramlab.system.frames asset "Nvidia"
    python -m gramlab.system.frames drug "metformin"
    POST /api/inspect {"frame": "asset", "subject": "Nvidia"}

A slot is filled by running its questions through the chat's existing routes (facts synthesis, aspect passages,
attribute numbers, pathway) and keeping what matches the slot's relations; a number counts only with a unit and,
where the slot asks for it, a date.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

TIER = {"filing": 1, "regulator": 1, "series": 1, "paper": 1, "encyclopaedia": 2, "leaflet": 2, "news": 3}


@dataclass
class Slot:
    name: str
    questions: list                       # question templates with {s}
    relations: list                       # relations whose merged facts fill the slot
    needs_number: bool = False            # a fact counts only with a number+unit
    needs_date: bool = False
    note: str = ""
    cue: str = ""                         # regex a fact's sentence must match (expectations: expect|forecast|guidance…)


FRAMES = {
    "asset": [
        Slot("identity", ["{s}", "what is {s}"], ["is_a", "class", "alias", "role"], note="what it is, sector, listing"),
        Slot("business conditions", ["revenue of {s}", "{s} products", "competitors of {s}", "{s} market share", "{s} customers suppliers"],
             ["number", "affects", "treats"], needs_number=True, needs_date=True, note="revenue, margins, growth, customers, suppliers, competitors"),
        Slot("financial conditions", ["debt of {s}", "{s} valuation", "{s} cash", "{s} credit rating", "{s} market capitalization"],
             ["number"], needs_number=True, needs_date=True, note="debt, cash, valuation multiples, rating"),
        Slot("dependencies", ["{s} suppliers", "{s} customers", "{s} depends on", "{s} geographic revenue"],
             ["affects", "number"], note="supplier / customer / product / geography concentration — the quiet failure modes",
             cue=r"\b(?:depend|suppl|customer|client|manufactur|contract|sole|single|concentrat|accounts? for|revenue from|sales (?:in|to)|exposure)"),
        Slot("environment", ["regulation of {s}", "{s} industry", "how does inflation affect {s}", "how do interest rates affect {s}"],
             ["affects", "caution", "causes"], note="industry trend, regulation, rates, inflation, FX, supply chain", cue=r"\b(?:regulat|restrict|tariff|sanction|export|import|supply|shortage|demand|competit|rival|market|industry|inflation|interest rate|recession|subsid|antitrust)"),
        Slot("expectations", ["{s} guidance", "{s} forecast", "{s} backlog", "{s} capital expenditure plans"],
             ["number", "affects"], needs_date=True, note="guidance, consensus, backlog — hedges kept", cue=r"\b(?:expect|expects|expected|forecast|guidance|project|projected|plans?|will|estimate|outlook|target|anticipat)"),
        
        Slot("bubble indicators", ["{s} valuation history", "{s} price to earnings", "{s} share of index", "{s} leverage"],
             ["number"], needs_number=True, note="derived from slots 2–3: valuation vs own history and peers, concentration, leverage, narrative density"),
        Slot("human factor", ["who is the CEO of {s}", "founder of {s}", "{s} ownership structure", "{s} board", "{s} executive departures"],
             ["role", "founded"], note="CEO/founder tenure, control structure, key-person dependence, governance events — events and dates, no judgments"),
        Slot("other", ["{s} lawsuit", "{s} sanctions", "{s} recall", "{s} controversy"], ["causes", "caution", "affects"], needs_date=True, note="litigation, sanctions, recalls", cue=r"\b(?:lawsuit|sued|settlement|fine|fined|sanction|recall|investigation|antitrust|regulator|court)"),
    ],
    "drug": [
        Slot("identity", ["{s}", "what is {s}"], ["is_a", "class", "alias"]),
        Slot("indications", ["what is {s} used for"], ["treats"]),
        Slot("mechanism", ["how does {s} work"], ["mechanism", "affects"]),
        Slot("adverse effects", ["side effects of {s}"], ["causes"]),
        Slot("cautions and interactions", ["contraindications of {s}", "{s} interactions"], ["caution", "affects"]),
        Slot("dosing and kinetics", ["dosage of {s}", "{s} half-life"], ["number"], needs_number=True),
    ],
    "food": [
        Slot("identity", ["{s}", "what is {s}"], ["is_a", "class", "alias"]),
        Slot("composition", ["nutrients in {s}", "{s} contains"], ["affects", "number"], note="contains / rich in, mg per 100 g"),
        Slot("effects", ["health effects of {s}", "how does {s} affect the body"], ["affects", "causes", "treats"]),
        Slot("cautions", ["risks of {s}", "{s} allergy"], ["caution", "causes"]),
    ],
}


YEAR = re.compile(r"\b((?:19|20)\d{2})\b")
SUPERLATIVE = re.compile(r"\b(largest|biggest|leading|leader|dominant|fastest[- ]growing|most valuable|number one|no\. 1|top|record)\b", re.I)


def _num(v: str):
    """'US$26.97 billion (2023)' -> 26.97e9; '80 %' -> 80; None when not parseable."""
    m = re.search(r"(\d[\d,]*\.?\d*)", v)
    if not m:
        return None
    x = float(m.group(1).replace(",", ""))
    scale = {"trillion": 1e12, "billion": 1e9, "bn": 1e9, "million": 1e6}
    for k, f in scale.items():
        if re.search(r"\b" + k + r"\b", v, re.I):
            return x * f
    return x


@dataclass
class Dossier:
    frame: str
    subject: str
    slots: dict = field(default_factory=dict)      # name -> list of (text, support, sources, tier)
    read: list = field(default_factory=list)
    missing: list = field(default_factory=list)
    numbers: list = field(default_factory=list)    # (metric, value_text, year, source)
    events: list = field(default_factory=list)     # (year, text, source)
    claims: list = field(default_factory=list)     # superlative statements to test against numbers

    def trends(self):
        """Same metric at several dates -> direction; one point -> 'no trend'."""
        by = {}
        for metric, vtext, year, src in self.numbers:
            if year and _num(vtext) is not None:
                # a trend compares like with like: percentages and currency amounts of the same metric are two series
                unit = "%" if re.search(r"%|percent", vtext) else ("$" if re.search(r"US\$|\$|USD|dollars|€|£|EUR|GBP", vtext, re.I) else "")
                key = metric if not unit else f"{metric} ({unit})"
                prev = by.setdefault(key, {}).get(year)
                if prev is None or abs(_num(vtext)) > abs(prev[0]):     # the largest figure of a year is the headline one
                    by[key][year] = (_num(vtext), vtext, src)
        out = []
        for metric, pts in by.items():
            ys = sorted(pts)
            if len(ys) >= 2:
                a, b = pts[ys[0]][0], pts[ys[-1]][0]
                direction = "up" if b > a * 1.02 else ("down" if b < a * 0.98 else "flat")
                chg = f"{(b / a - 1) * 100:+.0f}%" if a else ""
                out.append(f"{metric}: {direction} {chg} {ys[0]}→{ys[-1]} (" + ", ".join(f"{pts[y][1]} [{pts[y][2]}]" for y in ys) + ")")
            else:
                out.append(f"{metric}: {pts[ys[0]][1]} [{pts[ys[0]][2]}] — one point, no trend")
        return out

    def consistency(self):
        """A superlative claim without a supporting number in the dossier is flagged, not believed."""
        out = []
        metrics = {m for m, _, _, _ in self.numbers}
        for text, src in self.claims:
            tl = text.lower()
            backed = (("share" in metrics or "market share" in metrics) and re.search(r"leading|leader|dominant|largest|biggest|number one|top", tl)) \
                or (("revenue" in metrics or "sales" in metrics) and re.search(r"fastest|growing|largest|biggest|record", tl)) \
                or ("market capitalization" in metrics and re.search(r"most valuable|largest|biggest", tl))
            out.append(f"{'backed by a number in the dossier' if backed else 'unbacked'}: \"{text[:90]}\" [{src}]" + ("" if backed else " — no number in the dossier supports it"))
        return out

    def confidence(self):
        filled = [k for k, v in self.slots.items() if v]
        total = len(self.slots)
        dated = sum(1 for _, _, y, _ in self.numbers if y)
        tier1 = sum(1 for v in self.slots.values() for it in v if it[3] <= 1)
        return f"{len(filled)}/{total} slots filled; {len(self.numbers)} numbers ({dated} dated); {tier1} facts from tier-1 sources (filings/regulators/series) — provenance is the confidence"

    def render(self):
        lines = [f"{self.frame} inspection — {self.subject}"]
        for name, items in self.slots.items():
            if not items:
                continue
            lines.append(f"{name}:")
            for text, support, sources, tier in items[:8]:
                lines.append(f"  • {text}  [{support}: {'; '.join(sources[:2])}{' — unconfirmed (tier 3 only)' if tier >= 3 else ''}]")
        tr = self.trends()
        if tr:
            lines.append("trends:"); lines += [f"  • {t}" for t in tr[:8]]
        if self.events:
            lines.append("timeline:")
            for y, text, src in sorted(self.events)[:12]:
                lines.append(f"  {y}: {text} [{src}]")
        cs = self.consistency()
        if cs:
            lines.append("claims vs numbers:"); lines += [f"  • {c}" for c in cs[:6]]
        if self.missing:
            lines.append("missing: " + "; ".join(self.missing))
        lines.append("confidence: " + self.confidence())
        lines.append(f"read: {', '.join(self.read[:10])}")
        return "\n".join(lines)


_TIER_INDEX = None


def _tier_of(title: str) -> int:
    """Credibility tier of the shard that holds the article (rule 3.2): module/user shards carry the tier set in their
    options; Wikipedia shards are 2."""
    ix = _TIER_INDEX
    if ix is not None and hasattr(ix, "tier_of_title"):
        try:
            return ix.tier_of_title(title)
        except Exception:
            pass
    return TIER["encyclopaedia"]


def inspect(chat, frame: str, subject: str) -> Dossier:
    from .facts import verb_class, LABEL
    from .synth import Synthesizer
    global _TIER_INDEX
    _TIER_INDEX = chat.index
    spec = FRAMES[frame]
    d = Dossier(frame, subject)
    syn = Synthesizer(chat.index, chat.system, k_articles=12, title_map=chat._title)
    seen_text = set()
    for slot in spec:
        items = []
        for qt in slot.questions:
            q = qt.format(s=subject)
            try:
                res = syn.synthesize(q, subject=subject)
            except Exception:
                continue
            d.read = list(dict.fromkeys(d.read + res["articles"]))
            for g in res.get("about", []):                       # others' statements about the subject (founder, CEO, owner)
                if slot.name == "human factor" and g.relation in ("founded", "role"):
                    text = f"{g.facts[0].subject} {g.facts[0].value if g.relation == 'founded' else 'served as'} {g.written}"
                    if text not in seen_text:
                        seen_text.add(text); items.append((text, g.support, g.sources, 2))
                        for f in g.facts:
                            ym = YEAR.search(f.sentence)
                            if ym and (ym.group(1), text, f.source) not in d.events:
                                d.events.append((ym.group(1), text, f.source))
            for g in res.get("facts", []):
                if g.relation not in slot.relations and not (g.relation.endswith("affects") and "affects" in slot.relations):
                    continue
                if slot.needs_number and g.relation != "number":
                    continue
                if slot.cue and not any(re.search(slot.cue, f.sentence, re.I) for f in g.facts):
                    continue
                if g.relation == "number":
                    vals = g.values
                    if not vals:
                        continue
                    text = f"{g.obj}: " + ", ".join(f"{v} ({s})" for v, s in vals[:3])
                    for v, src in vals:
                        ym = YEAR.search(v)
                        rec = (g.obj, v, ym.group(1) if ym else "", src)
                        if rec not in d.numbers:
                            d.numbers.append(rec)
                elif g.relation.endswith("affects"):
                    text = f"{verb_class(g.facts[0].value)} {g.obj}"
                elif g.relation == "founded":
                    text = f"{g.facts[0].value} {g.written}"
                else:
                    text = f"{LABEL.get(g.relation, g.relation)} {g.written if g.relation in ('is_a', 'class', 'alias', 'role') else g.obj}"
                if slot.needs_date and not any(re.search(r"\b(?:19|20)\d{2}\b", f.sentence) for f in g.facts):
                    text += "  (no date in source)"
                if text in seen_text:
                    continue
                seen_text.add(text)
                items.append((text, g.support, g.sources, max((_tier_of(s) for s in g.sources), default=2)))
                for f in g.facts:
                    ym = YEAR.search(f.sentence)
                    if ym and g.relation in ("founded", "role", "causes", "caution") or (ym and slot.name in ("human factor", "other", "environment")):
                        ev = (ym.group(1), text, f.source)
                        if ev not in d.events:
                            d.events.append(ev)
                    if SUPERLATIVE.search(f.sentence) and (f.sentence, f.source) not in d.claims:
                        d.claims.append((f.sentence, f.source))
        items.sort(key=lambda x: -x[1])
        d.slots[slot.name] = items
        if not items:
            d.missing.append(slot.name + (f" ({slot.note})" if slot.note else ""))
    return d


def main(argv=None):
    import sys
    from .local import load
    args = argv or sys.argv[1:]
    if len(args) < 2 or args[0] not in FRAMES:
        print("usage: python -m gramlab.system.frames <asset|drug|food> <subject>"); return
    chat, _ = load()
    print(inspect(chat, args[0], " ".join(args[1:])).render())


if __name__ == "__main__":
    main()
