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


@dataclass
class Dossier:
    frame: str
    subject: str
    slots: dict = field(default_factory=dict)      # name -> list of (text, support, sources, tier)
    read: list = field(default_factory=list)
    missing: list = field(default_factory=list)

    def render(self):
        lines = [f"{self.frame} inspection — {self.subject}"]
        for name, items in self.slots.items():
            if not items:
                continue
            lines.append(f"{name}:")
            for text, support, sources, tier in items[:8]:
                lines.append(f"  • {text}  [{support}: {'; '.join(sources[:2])}{' — unconfirmed (tier 3 only)' if tier >= 3 else ''}]")
        if self.missing:
            lines.append("missing: " + "; ".join(self.missing))
        lines.append(f"read: {', '.join(self.read[:10])}")
        return "\n".join(lines)


def _tier_of(title: str) -> int:
    return TIER["encyclopaedia"]        # the passage store records no tier yet (rule 3.2); every article is encyclopaedic


def inspect(chat, frame: str, subject: str) -> Dossier:
    from .facts import verb_class, LABEL
    from .synth import Synthesizer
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
                elif g.relation.endswith("affects"):
                    text = f"{verb_class(g.facts[0].value)} {g.obj}"
                else:
                    text = f"{LABEL.get(g.relation, g.relation)} {g.written if g.relation in ('is_a', 'class', 'alias', 'role') else g.obj}"
                if slot.needs_date and not any(re.search(r"\b(?:19|20)\d{2}\b", f.sentence) for f in g.facts):
                    text += "  (no date in source)"
                if text in seen_text:
                    continue
                seen_text.add(text)
                items.append((text, g.support, g.sources, max((_tier_of(s) for s in g.sources), default=2)))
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
