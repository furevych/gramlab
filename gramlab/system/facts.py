"""Facts: typed relations from encyclopaedic and medical prose, merged across sources.

The verb records of the linker (actor → action → patient) carry narrative ("Curie discovered polonium"). Descriptive
text is mostly copular and nominal — "X is a biguanide", "X is used to treat Y", "side effects include A, B and C",
"X works by lowering Z", "X may rarely cause W" — and most of its content sits in lists after one verb. This module
reads those shapes directly:

    relation      pattern family                                   object(s)
    is_a          X is a/an/the <class>                            class phrase
    class         in a class of drugs called / belongs to / classified as
    treats        used to treat / for the treatment of / indicated for / medication for / to treat
    mechanism     works by <gerund phrase>, <gerund phrase>
    causes        side effects include / may (rarely) cause / can cause / common side effects …
    caution       should not / not recommended / tell your doctor if you have / contraindicated
    alias         sold under the brand name / brand names:
    number        <value> <unit> with the nearest attribute word

Every fact carries: subject, relation, object (canonical and as written), polarity (asserted / negated), certainty
(from hedges: rarely < may/can < plain < commonly/usually), the source title and the sentence. merge() groups facts
by (relation, canonical object) with containment ("type 2 (noninsulin-dependent) diabetes" ⊂ "type 2 diabetes") and
counts distinct sources: support. render() writes the merged picture as plain sentences with the support in brackets.

No model, no vocabulary beyond a short spelling/synonym table; everything is traceable to a sentence.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

# ------------------------------------------------------------------------------------------------ normalisation
SPELL = {"diarrhoea": "diarrhea", "anaemia": "anemia", "oedema": "edema", "haemorrhage": "hemorrhage", "tumour": "tumor",
         "paediatric": "pediatric", "oesophagus": "esophagus", "stomach ache": "stomach pain", "wind": "flatulence",
         "sickness": "nausea", "feeling sick": "nausea", "being sick": "vomiting", "type2": "type 2", "type ii": "type 2",
         "type i ": "type 1 ", "non-insulin-dependent": "", "noninsulin-dependent": "", "mellitus": "", "sugar": "glucose"}
_DET = re.compile(r"^(?:the|a|an|some|any|your|its|their|his|her|certain|other|more|most|many)\s+", re.I)
_PAREN = re.compile(r"\s*\([^)]*\)")
HEDGE = [("rare", 0.3), ("rarely", 0.3), ("in rare cases", 0.3), ("uncommonly", 0.4), ("may", 0.6), ("might", 0.6), ("can", 0.65), ("could", 0.6),
         ("sometimes", 0.6), ("possibly", 0.5), ("commonly", 0.9), ("common", 0.9), ("usually", 0.9), ("often", 0.85), ("frequently", 0.85)]
GENERIC = {"it", "them", "you", "people", "patients", "this", "that", "side effects", "effects", "symptoms", "condition", "conditions",
           "problems", "others", "other medications", "other uses", "results", "better results", "side effect"}
NEG = re.compile(r"\b(?:not|never|no|cannot|does not|doesn't|isn't|is not|are not|should not|shouldn't|without)\b", re.I)


def canon(s: str) -> str:
    s = _PAREN.sub("", str(s)).strip().strip(".;:, ").lower()
    for k, v in SPELL.items():
        s = s.replace(k, v)
    s = _DET.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^(?:symptoms of|the risk of|risk of|levels of|the treatment of|treatment of|people with|patients with|those with)\s+", "", s)
    s = re.sub(r"\s+(?:particularly|especially|but|although|while|when|unless)\b.*$", "", s)
    return s


def split_list(s: str):
    """'diarrhea, nausea, vomiting, wind (flatulence), indigestion, and headache' -> items. Keeps 'A and B' together
    only when neither side alone is a noun phrase of its own list (we don't know, so we split on and/or too)."""
    s = _PAREN.sub("", s)
    s = re.sub(r"\b(?:including|such as|especially|particularly|for example|e\.g\.)\b", ",", s, flags=re.I)
    s = re.sub(r"\b(?:people|patients|those|anyone|adults|children) (?:with|who have|who are)\s+", "", s, flags=re.I)
    toks = re.split(r"(,|;|\bor\b|\band\b|\bas well as\b|/)", s)
    parts, seps = toks[0::2], toks[1::2]
    # distribute a shared head over "X or Y problems" / "X and Y problems" (not over commas): "liver or kidney
    # problems" -> "liver problems", "kidney problems"
    for i, sep in enumerate(seps):
        a, b = parts[i].strip(), parts[i + 1].strip()
        if sep.strip() in ("or", "and") and a and b and len(a.split()) == 1 and len(b.split()) == 2 and not a.endswith("s") and a[:1].islower():
            parts[i] = a + " " + b.split()[1]
    out = []
    for p in parts:
        p = p.strip(" .:;")
        p = re.sub(r"\b(?:etc|others?|among others|more)\b\.?$", "", p, flags=re.I).strip(" ,")
        if p and len(p.split()) <= 8 and not re.fullmatch(r"(?:the|a|an|to|in|of|with)?", p, flags=re.I):
            out.append(p)
    return out


def certainty(sentence: str, span_start: int) -> float:
    window = sentence[max(0, span_start - 60):span_start + 10].lower()
    c = 1.0
    for word, val in HEDGE:
        if re.search(r"\b" + re.escape(word) + r"\b", window):
            c = min(c, val) if val < 0.8 else max(c, val) if c == 1.0 else c
    return c


@dataclass
class Fact:
    subject: str
    relation: str
    obj: str                      # canonical
    written: str                  # as in the text
    polarity: str = "asserted"    # asserted | negated
    certainty: float = 1.0
    source: str = ""
    sentence: str = ""
    value: str = ""               # for number facts

    def key(self):
        return (self.relation, self.obj)


# ------------------------------------------------------------------------------------------------ patterns
_END = r"(?=[.;]|$|,\s*(?:which|that|and (?:is|was|may|can)|but)\b)"
P = {
    "is_a": re.compile(r"\b(?:is|was|are) (?:the )?(?:main |most |a |an |the )?((?:[A-Za-z][\w\-]* ){0,4}?(?:medication|medicine|drug|agent|compound|treatment|therapy|condition|disease|hormone|enzyme|protein|biguanide|antibiotic|vaccine|procedure|syndrome|disorder|infection|substance|chemical element|element|chemical compound|chemical|inhibitor|analgesic|antidepressant|vitamin|mineral|metal|ion|molecule|receptor|channel|pump|neurotransmitter|organ|cell|tissue|gland|nerve|bone|muscle|system|company|corporation|conglomerate|firm|bank|manufacturer|retailer|organization|organisation|institution|university|agency|party|city|town|village|country|state|province|region|river|mountain|lake|island|sea|ocean|language|species|animal|plant|tree|bird|fish|insect|planet|star|galaxy|comet|programming language|algorithm|software|protocol|framework|library|operating system|website|platform|service|product|device|vehicle|aircraft|ship|weapon|building|bridge|road|railway|airport|stadium|museum|festival|holiday|event|war|battle|treaty|law|concept|theory|method|technique|field|discipline|sport|game|art form|genre|currency|index|market|instrument|commodity|fund|tax|policy|doctrine|movement|religion|philosophy|period|era|dynasty|empire|kingdom|republic|supplier|provider|producer|maker|developer|operator|publisher|designer|exporter|importer|owner|holding company|subsidiary|brand|chain|startup|unicorn)s?)\b", re.I),
    "role": re.compile(r"\b(?:served as|serving as|became|was elected|was appointed|worked as|reigned as)\s+(?:the |a |an )?(?:\d+(?:st|nd|rd|th) )?([A-Za-z][\w\- ]{2,40}?)(?= of | from | in | until | between | for |[.;,]|$)", re.I),
    "class": re.compile(r"\b(?:in a class of (?:\w+ )?(?:drugs|medications|medicines) called|belongs? to (?:the |a )?(?:drug )?class(?: of)?|classified as (?:a |an )?|is (?:a |an )?member of the)\s+([A-Za-z][\w\- ]{2,40}?)" + _END, re.I),
    "treats": re.compile(r"\b(?:used (?:alone or with [^,.]+,? |together with [^,.]+? |with [^,.]+? |as (?:a |an )?(?:adjunct|treatment) [^,.]*?)?to (?:treat|control|manage|prevent|lower|reduce)|for the treatment of|indicated (?:for|as [^,.]*? to improve)|(?:medication|medicine|drug|treatment|therapy) (?:for|of)|(?:treats|controls|prevents))\s+([^.;]+?)" + _END, re.I),
    "mechanism": re.compile(r"\b(?:works? by|acts? by|functions? by|exerts? its effects? by)\s+([^.;]+?)" + _END, re.I),
    "causes": re.compile(r"\b(?:(?:common |serious |rare |possible |other |but )*(?:side[- ]effects?|adverse (?:effects?|reactions?)|symptoms|effects)(?: of [^,.]+?)? (?:include|are|were|may include|can include)|(?:may|can|could|might|does|will)? ?(?:rarely |sometimes |occasionally |also )?(?:causes?|leads? to|results? in|increases? the risk of|is associated with)(?: a serious,? life-threatening condition called)?)\s+([^.;]+?)" + _END, re.I),
    "caution": re.compile(r"\b(?:should not be (?:used|taken) (?:by|in|if)|not recommended (?:for|in|if)|contraindicated (?:in|for)|avoid(?:ed)? (?:in|if)|may not (?:suit|be suitable for)|tell your doctor if you have|not suitable for)\s+([^.;]+?)" + _END, re.I),
    "alias": re.compile(r"\b(?:sold under the brand names?|brand names?:?|also (?:known|called) as|also known as|marketed as)\s+([^.;,]+?)(?=,|\s+among others|[.;]|$)", re.I),
    "affects": re.compile(r"\b(is |are )?(regulates?|activates?|inhibits?|blocks?|binds?(?: to)?|stabilizes?|modulates?|antagonizes?|relaxes?|contracts?|stimulates?|suppresses?|promotes?|maintains?|supports?|lowers?|raises?|increases?|decreases?|reduces?|required for|needed for|necessary for|essential for|a cofactor (?:for|in|of)|involved in|participates? in|plays? an? (?:\w+ )?role in|contributes? to|acts? as an? (?:[\w-]+ ){0,3}?(?:antagonist|agonist|blocker|cofactor|inhibitor|activator) (?:of|at|for|on)|competes? with|crosses|enters|affects?|influences?|found in|located in|present in|occurs? in|expressed in|stored in|concentrated in|absorbed in|excreted by|depends? on|relies on|rely on|sources? from|outsources? to|supplies|supplied by|manufactured by|produced by|distributed by|partners? with|licenses? from|exports? to|imports? from)\s+(?:the |a |an )?([^.;]+?)" + _END, re.I),
    "founded": re.compile(r"\b(?:co-?founded|founded|established|created|launched|acquired|bought|owns?|owned|sold|spun off|merged with|invested in|leads?|led|heads?|headed|chairs?|runs?)\s+(?:the |a |an )?([A-Z][\w&.\- ]{1,40}?)(?= in \d| with | and | as | for | from |[.;,]|$)"),
    "not_treats": re.compile(r"\b(?:is not (?:used|indicated) (?:to treat|for)|does not (?:treat|cure)|not for)\s+([^.;]+?)" + _END, re.I),
}
NUMBER = re.compile(r"((?:US\$|\$|€|£|¥)?\s?\d[\d,.]*(?:\s*(?:to|–|-)\s*\d[\d,.]*)?(?:\s*(?:billion|million|trillion|bn))?)\s*(mg|g|mcg|µg|ml|hours?|hrs?|days?|weeks?|years?|%|percent|times (?:a|per) day|litres?|liters?|L\b|kg|employees|people|units|shares|USD|EUR|GBP|(?:current\s+)?(?:US\s+)?dollars|euros|index points|basis points)?", re.I)
ATTR_WORDS = re.compile(r"\b(dose|doses|dosage|half-life|bioavailability|volume|incidence|patients|absorption|duration|age|weight|price|cost|revenue|revenues|sales|net income|profit|loss|debt|cash|market capitalization|market cap|valuation|market share|share|employees|dividend|earnings|eps|assets|liabilities|equity|interest rate|inflation|gdp|population|area|budget|funding|backlog|guidance|margin|growth)\b", re.I)
_SENT_RAW = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_ABBR = re.compile(r"\b(?:Inc|Ltd|Co|Corp|St|Dr|Mr|Mrs|Ms|No|vs|Jr|Sr|Mt|Ft|Lt|Gen|Prof|Rev|Hon|approx|est|ca|U\.S|e\.g|i\.e)\.$")


class _Splitter:
    """Sentence splitter that does not break after common abbreviations ('Amazon.com, Inc. is …')."""

    def split(self, text, maxsplit=0):
        parts = _SENT_RAW.split(text)
        out = []
        for p in parts:
            if out and _ABBR.search(out[-1]):
                out[-1] = out[-1] + " " + p
            else:
                out.append(p)
        if maxsplit and len(out) > maxsplit + 1:
            out = out[:maxsplit] + [" ".join(out[maxsplit:])]
        return out


SENT = _Splitter()


def first_sentence(text: str, limit: int = 260) -> str:
    return SENT.split(text.strip(), maxsplit=1)[0][:limit]


CLAUSE = re.compile(r"\s+(?:and|but|;)\s+(?=(?:also\s+)?(?:acts?|serves?|functions?|regulates?|activates?|inhibits?|blocks?|binds?|relaxes?|contracts?|lowers?|raises?|increases?|decreases?|reduces?|stimulates?|suppresses?|promotes?|maintains?|supports?|stabilizes?|modulates?|is|was|are|has|have|works?|helps?|causes?|may|can|does not|is not)\b)", re.I)


def sentences(text: str):
    """Sentences, with 'X does A and does B' split into two clauses so each predicate is read on its own. Returns
    (clause, first_clause_of_its_sentence) pairs so a later clause can inherit the sentence's subject."""
    out = []
    for s in SENT.split(text.strip()):
        s = s.strip()
        if not s:
            continue
        parts = [p.strip() for p in CLAUSE.split(s) if p.strip()]
        for p in parts:
            out.append((p, parts[0]))
    return out


def subject_of(sentence: str, default: str) -> str:
    """The grammatical subject when the sentence starts with a name/noun phrase before the first verb; else the default."""
    m = re.match(r"^((?:[A-Z][\w\-']*|the|this|these)(?: [\w\-'&.]+){0,4}?)(?:\s*\([^)]*\))?(?:,[^,]*,)?\s+(?:is|was|are|were|has|have|had|may|can|does|do|did|works?|belongs?|helps?|controls?|treats?|causes?|comes?|should|will|contains?|co-?founded|founded|serves?|served|reported|competes?|depends?|owns?|acquired|announced|employs?|operates?|manufactures?|designs?|sells?|produces?)\b", sentence)
    if m and m.group(1).lower() not in ("it", "this", "these", "they", "the", "this medication", "this medicine", "the drug") \
            and not re.match(r"(?:In|On|At|By|During|After|Before|Since|For|With|From|As|Under|Over|Between|Through|Until|While|When|If|Although|Because|However|Today|Yesterday|There|Here|Each|Every|Some|Many|Most|All|No)\b", m.group(1)):
        return m.group(1)
    return default


def extract(text: str, source: str = "", subject: str = "") -> list[Fact]:
    from .questions import HEAD, PROFESSION_SET, NOT_A_PERSON_NOUNS
    facts = []
    for si, (sent, head_clause) in enumerate(sentences(text)):
        explicit = subject_of(head_clause, "")
        subj = explicit or subject
        if not subj:
            continue
        # "Its metropolitan area … has a population of 41 million": a possessive-pronoun subject belongs to the
        # article's subject; the possessed noun phrase qualifies the attribute ("metropolitan area population")
        part_of = ""
        mp = re.match(r"^(?:its|his|her|their)\s+(.+)$", explicit or "", re.I)
        if mp and subject:
            part_of, subj = mp.group(1).strip().lower(), subject
        if si == 0:
            m = HEAD.search(sent[:300])
            if m:
                head = m.group(2).lower()
                is_prof = lambda h: h not in NOT_A_PERSON_NOUNS and (h in PROFESSION_SET or h.rstrip("s") in PROFESSION_SET or (len(h) >= 6 and h.endswith(("ist", "ian"))))
                if is_prof(head):
                    facts.append(Fact(subj, "is_a", canon(m.group(1) + m.group(2)), (m.group(1) + m.group(2)).strip(), "asserted", 1.0, source, sent))
                else:
                    # "was a Polish and naturalized-French physicist and chemist": HEAD stops at the first adjective
                    # before 'and'; the professions are the nouns of that phrase, up to the first clause break
                    profs = []
                    for w in re.findall(r"[A-Za-z][A-Za-z'-]*", (m.group(1) + m.group(2) + sent[m.end():m.end() + 120])):
                        wl = w.lower()
                        if is_prof(wl) and wl != "christ":
                            profs.append(w)
                        elif wl in ("and", "or", "a", "an", "the") or "-" in w or w[0].isupper() or wl.endswith(("ish", "ese", "ian", "an", "ch", "ic", "al", "ed")):
                            continue                                    # adjective or connector: keep walking the phrase
                        else:
                            break                                       # 'commemorating', 'who' …: the phrase is over
                    for w in profs[:3]:
                        facts.append(Fact(subj, "is_a", canon(w), w, "asserted", 1.0, source, sent))
        neg_sent = bool(NEG.search(sent))
        state = ""
        ms = re.match(r"^(.+?)\s+(deficiency|excess|toxicity|overdose|supplementation|intake)$", subj or "", re.I)
        if ms:
            subj, state = ms.group(1), ms.group(2).lower()
        elif subj and re.match(r"^(?:" + re.escape(subj) + r")\s+(?:deficiency|excess|toxicity|overdose|supplementation|intake)\b", sent, re.I):
            state = re.match(r"^" + re.escape(subj) + r"\s+(\w+)", sent, re.I).group(1).lower()
        for rel, rx in P.items():
            for m in rx.finditer(sent):
                verb = ""
                if rel == "affects":
                    verb = re.sub(r"\s+", " ", (m.group(2) or "").lower()).strip()
                    obj_text = m.group(3)
                elif rel == "founded":
                    verb = m.group(0)[: m.start(1) - m.start()].strip().lower()
                    verb = re.sub(r"\s+(?:the|a|an)$", "", verb)
                    obj_text = m.group(1)
                else:
                    obj_text = m.group(1)
                pol = "asserted"
                r = rel
                if rel == "not_treats":
                    r, pol = "treats", "negated"
                elif rel in ("treats", "causes") and re.search(r"\b(?:not|does not|doesn't|cannot)\b", sent[max(0, m.start() - 25):m.start()], re.I):
                    pol = "negated"
                if rel == "causes":
                    mneg = re.match(r"\s*(?:little or no|little|no|few|minimal|relatively little|relatively modest)\s+(.*)$", obj_text, re.I)
                    if mneg:
                        obj_text, pol = mneg.group(1), "negated"
                    if re.match(r"\s*(?:exhibits|has|shows)\b", obj_text, re.I):
                        continue
                obj_text = re.sub(r"\s+(?:among(?:st)? others?|and others|etc\.?)\s*$", "", obj_text)
                items = split_list(obj_text) if rel in ("treats", "causes", "caution", "alias", "mechanism", "affects") else [obj_text]
                if rel == "mechanism":
                    items = [i for i in items if re.match(r"\w+ing\b", i)] or items[:1]
                cert = certainty(sent, m.start())
                if rel == "is_a" and re.search(r"\b(?:biguanide|sulfonylurea|statin|antibiotic|antidepressant|anticoagulant|antihistamine|benzodiazepine|opioid|beta[- ]blocker|ace inhibitor|inhibitor|agonist|antagonist|corticosteroid|steroid|nsaid|diuretic|antipsychotic|anticonvulsant|antiviral|antifungal|vaccine|analgesic|bronchodilator|glucocorticoid)s?\b", obj_text, re.I):
                    cls = re.sub(r"^(?:main |first-line |oral |common |widely used )+", "", obj_text.strip(), flags=re.I)
                    facts.append(Fact(subj, "class", canon(cls), cls, "asserted", certainty(sent, m.start()), source, sent))
                for it in items:
                    if re.match(r"\s*(?:exhibits?|has|have|shows?|is|are|was|were|does|do|may|can)\b", it, re.I):
                        continue
                    mv = re.match(r"\s*(regulates?|activates?|inhibits?|blocks?|binds?|stabilizes?|modulates?|relaxes?|contracts?|stimulates?|suppresses?|promotes?|maintains?|supports?|lowers?|raises?|increases?|decreases?|reduces?)\s+(?:the |a |an )?(.+)$", it, re.I)
                    item_verb = verb
                    if mv and rel in ("affects", "mechanism"):
                        item_verb, it = mv.group(1).lower(), mv.group(2)
                        r = "affects"
                    it = re.sub(r"^(?:more than|over|about|approximately|at least|nearly|some)\s+", "", it.strip())
                    c = canon(it)
                    if not c or len(c) < 3 or c in GENERIC or c.startswith(("in ", "to ", "for ", "with ")) or re.search(r"\b(?:is|are|was|were|has|have|not)\b", c):
                        continue
                    facts.append(Fact(subj, (state + "_" + r) if state and r in ("causes", "affects", "treats") else r, c, it.strip(), pol, cert, source, sent, value=item_verb))
        for m in NUMBER.finditer(sent):
            val = m.group(1).strip()
            if not val or not re.search(r"\d", val):
                continue
            if not m.group(2) and not re.match(r"(?:US\$|\$|€|£|¥)", val) and not re.search(r"(?:billion|million|trillion|bn)$", val, re.I):
                continue
            attr = None
            if re.match(r"\s*(?:residents|inhabitants|people)\b", sent[m.end():m.end() + 14], re.I):
                attr = re.search(r"(population)", "population")     # "with 41 million residents" states the population
            before = list(ATTR_WORDS.finditer(sent[max(0, m.start() - 80):m.start()]))
            attr = attr or (before[-1] if before else None) or ATTR_WORDS.search(sent[m.end():m.end() + 40])   # the nearest attribute word before the number
            if attr:
                year = re.search(r"\b(?:19|20)\d{2}\b", sent)
                aname = (part_of + " " + attr.group(1)).strip() if part_of else attr.group(1)
                facts.append(Fact(subj, "number", canon(aname), aname, "asserted", 1.0, source, sent, value=(f"{val} {m.group(2) or ''}".strip() + (f" ({year.group(0)})" if year else ""))))
    return facts


# ------------------------------------------------------------------------------------------------ merging
@dataclass
class Merged:
    relation: str
    obj: str
    written: str
    facts: list = field(default_factory=list)

    @property
    def sources(self):
        return sorted({f.source for f in self.facts if f.source})

    @property
    def support(self):
        """Independent sources only: two articles that carry the same sentence word for word (a mirror, a syndicated
        release, a copied paragraph) are one source; the copies are listed under `mirrors`."""
        seen, n = set(), 0
        for f in self.facts:
            key = re.sub(r"\W+", " ", f.sentence.lower()).strip()
            if key in seen:
                continue
            seen.add(key); n += 1
        return n or len(self.facts)

    @property
    def mirrors(self):
        by = {}
        for f in self.facts:
            by.setdefault(re.sub(r"\W+", " ", f.sentence.lower()).strip(), []).append(f.source)
        return {k: sorted(set(v)) for k, v in by.items() if len(set(v)) > 1}

    @property
    def polarity(self):
        pols = {f.polarity for f in self.facts}
        return "disputed" if len(pols) > 1 else pols.pop()

    @property
    def certainty(self):
        return sum(f.certainty for f in self.facts) / max(1, len(self.facts))

    @property
    def values(self):
        return sorted({(f.value, f.source) for f in self.facts if f.value and f.relation == "number"})


NOISE = {"of", "the", "level", "levels", "blood", "hydrochloride", "tablets", "tablet", "oral", "high", "mellitus", "problems", "disease",
         "serious", "severe", "mild", "chronic", "acute", "some", "certain", "your", "in", "to", "treatment"}
DISTINGUISHING = {"gestational", "type", "juvenile", "childhood", "neonatal", "secondary", "primary"}
VERB_CLASS = {"inhibit": "inhibits", "block": "inhibits", "antagonize": "inhibits", "suppress": "inhibits", "decrease": "lowers", "reduce": "lowers", "lower": "lowers",
              "activate": "activates", "stimulate": "activates", "promote": "activates", "increase": "raises", "raise": "raises", "regulate": "regulates", "modulate": "regulates",
              "maintain": "supports", "support": "supports", "stabilize": "supports", "required": "required for", "needed": "required for", "necessary": "required for",
              "essential": "required for", "cofactor": "cofactor for", "involved": "involved in", "participate": "involved in", "role": "involved in", "contribute": "involved in",
              "bind": "binds", "compete": "competes with", "depend": "depends on", "relie": "depends on", "rely": "depends on", "source": "depends on", "outsource": "depends on", "supplie": "supplies", "supplied": "supplied by", "manufactured": "made by", "produced": "made by", "distributed": "distributed by", "partner": "partners with", "license": "licenses from", "export": "exports to", "import": "imports from", "found": "found in", "located": "found in", "present": "found in", "occur": "found in", "expressed": "found in", "stored": "stored in", "concentrated": "found in", "absorbed": "absorbed in", "excreted": "excreted by", "relax": "relaxes", "contract": "contracts", "cross": "crosses", "enter": "enters", "affect": "affects", "influence": "affects"}


def verb_class(v: str) -> str:
    w = re.sub(r"^(?:is |are )", "", v or "").split()
    for tok in w:
        t = tok.lower().rstrip("s").rstrip("e") if tok.lower() not in ("required", "needed", "necessary", "essential", "involved") else tok.lower()
        for k, cls in VERB_CLASS.items():
            if t.startswith(k.rstrip("e")[:5]) or tok.lower() == k:
                return cls
    return v


HEADS = {"problems": "disease", "issues": "disease", "impairment": "disease", "disorders": "disease", "disorder": "disease", "failure": "failure"}


def _fold(s: str) -> str:
    w = s.split()
    return " ".join(HEADS.get(x, x) for x in w)


def _same(a: str, b: str) -> bool:
    a, b = _fold(a), _fold(b)
    if a == b:
        return True
    aw, bw = a.split(), b.split()
    short, long_ = (aw, bw) if len(aw) <= len(bw) else (bw, aw)
    if not all(w in long_ for w in short):
        return False
    extra = [w for w in long_ if w not in short]
    if any(re.search(r"\d", w) for w in extra):                  # "type 1" vs "type 2": different things
        return False
    if all(w in NOISE for w in extra):
        return True
    # a modifier that distinguishes ("gestational diabetes" vs "diabetes") keeps them apart; one extra plain word
    # on a ≥2-word core is a variant ("severe allergic reactions" ~ "allergic reactions")
    return len(short) >= 2 and len(extra) <= 1 and extra[0] not in DISTINGUISHING if extra else True


def merge(facts: list[Fact]) -> list[Merged]:
    groups: list[Merged] = []
    for f in sorted(facts, key=lambda x: (x.relation, len(x.obj))):
        for g in groups:
            if g.relation == f.relation and (_same(g.obj, f.obj) if f.relation != "number" else g.obj == f.obj) and (f.relation != "affects" or verb_class(g.facts[0].value) == verb_class(f.value)):
                g.facts.append(f)
                if len(f.obj) < len(g.obj):
                    g.obj, g.written = f.obj, f.written
                break
        else:
            groups.append(Merged(f.relation, f.obj, f.written, [f]))
    return groups


ORDER = ["is_a", "role", "founded", "class", "alias", "treats", "mechanism", "affects", "causes", "deficiency_causes", "excess_causes", "toxicity_causes", "overdose_causes", "supplementation_affects", "supplementation_treats", "caution", "number"]
LABEL = {"is_a": "is", "role": "served as", "founded": "founded/owns", "class": "class", "affects": "acts on", "deficiency_causes": "deficiency causes", "excess_causes": "excess causes", "toxicity_causes": "toxicity causes",
         "overdose_causes": "overdose causes", "supplementation_affects": "supplementation acts on", "supplementation_treats": "supplementation used for", "alias": "also sold as", "treats": "used for", "mechanism": "works by",
         "causes": "may cause", "caution": "caution", "number": "numbers"}


FOCUS = {"side effects": ["causes"], "risks": ["causes", "caution"], "used": ["treats"], "treatment": ["treats"], "indications": ["treats"],
         "benefits": ["treats", "mechanism"], "mechanism": ["mechanism"], "manner": ["mechanism"], "dosage": ["number"], "dose": ["number"],
         "contraindications": ["caution"], "caution": ["caution"], "symptoms": ["causes"], "causes": ["causes"]}


def render(groups: list[Merged], subject: str, min_support: int = 1, max_items: int = 8, focus: str = "") -> str:
    by = defaultdict(list)
    for g in groups:
        by[g.relation].append(g)
    lines = []
    order = ORDER
    if focus and focus in FOCUS:
        order = FOCUS[focus] + [r for r in ORDER if r not in FOCUS[focus]]
    for rel in order:
        gs = [g for g in by.get(rel, []) if g.support >= min_support]
        if not gs:
            continue
        gs.sort(key=lambda g: (-g.support, -g.certainty, len(g.obj)))
        if rel == "number":
            parts = []
            for g in gs[:max_items]:
                vals = g.values
                shown = ", ".join(f"{v} ({s})" if s else v for v, s in vals[:4])
                parts.append(f"{g.obj}: {shown}")
            lines.append(f"{subject} — numbers: " + "; ".join(parts))
            continue
        parts = []
        for g in gs[:max_items]:
            tag = f"{g.support}" + ("" if g.polarity == "asserted" else f", {g.polarity}")
            hedge = "" if g.certainty >= 0.8 else (" (rare)" if g.certainty <= 0.35 else " (sometimes)")
            shown = g.written if rel in ('is_a', 'role', 'class', 'alias') else g.obj
            if rel.endswith("affects"):
                shown = f"{verb_class(g.facts[0].value)} {g.obj}"
            elif rel == "founded":
                shown = f"{g.facts[0].value} {g.written}"
            parts.append(f"{shown}{hedge} [{tag}]")
        lines.append(f"{subject} {LABEL[rel]}: " + "; ".join(parts))
    return "\n".join(lines)


def table(groups: list[Merged]):
    rows = []
    for g in sorted(groups, key=lambda g: (ORDER.index(g.relation) if g.relation in ORDER else 9, -g.support)):
        rows.append({"relation": g.relation, "object": g.obj, "support": g.support, "sources": g.sources, "polarity": g.polarity,
                     "certainty": round(g.certainty, 2), "values": [v for v, _ in g.values], "sentences": [(f.source, f.sentence) for f in g.facts][:3]})
    return rows
