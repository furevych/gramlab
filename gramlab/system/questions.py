"""Question comprehension: classify a question into a type with slots, answer the exact ones locally (arithmetic,
conversions, dates, dictionary, counting, simple word problems), and route the rest to retrieval with an answer-shape check.

    from gramlab.system.questions import understand, answer_local
    q = understand("who founded the Curie Institutes?")      # -> Question(type='agent', action='found', patient='the Curie Institutes')
    answer_local("15% of 80")                                  # -> "12"
    answer_local("days between 2024-02-10 and 2024-03-01")     # -> "20 days"

Types: definition, identity, agent, patient, yesno, time, place, quantity, reason, manner, list, comparison, dictionary,
arithmetic, conversion, date, counting, wordproblem, unknown. Local types return an exact string or None; retrieval types
carry `shape`, the check the retrieved passage must pass (see SHAPES).
"""
from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

# ------------------------------------------------------------------------------------------------ types
@dataclass
class Question:
    type: str
    text: str
    subject: str = ""          # X in "what is X", "who is X", actor in "what did X V"
    action: str = ""           # V
    patient: str = ""          # Y
    extra: dict = field(default_factory=dict)
    shape: str = ""            # answer-shape check for retrieval types


SHAPES = {
    "definition": "record (X, be, _) or lead sentence starting with X",
    "identity": "record about X with typer=person, or lead sentence starting with X",
    "agent": "record with action V and patient Y; answer = actor",
    "patient": "record with actor X and action V; answer = patient",
    "yesno": "record (X, V, Y) exists → yes; (Y, V, X) → reversed; negated → no; else unknown",
    "time": "passage with X and V and a date/year token",
    "place": "passage with X and an entity typed place",
    "quantity": "passage with X and a number",
    "reason": "passage with X, V and a causal cue (because, due to, since, so that, in order to, led to)",
    "manner": "passage with X and V",
    "list": "two or more records sharing X",
    "comparison": "two quantity lookups, then compare",
    "distance": "passage with X, Y and a number followed by a length unit",
}

_ALIASES = {"ww2": "world war ii", "wwii": "world war ii", "world war 2": "world war ii", "second world war": "world war ii", "the second world war": "world war ii",
            "ww1": "world war i", "wwi": "world war i", "world war 1": "world war i", "first world war": "world war i", "the great war": "world war i",
            "9/11": "september 11 attacks", "nine eleven": "september 11 attacks", "the fed": "federal reserve", "fed": "federal reserve",
            "us": "united states", "usa": "united states", "u.s.": "united states", "u.s.a.": "united states", "the us": "united states",
            "uk": "united kingdom", "u.k.": "united kingdom", "nyc": "new york city", "la": "los angeles", "sf": "san francisco",
            "dc": "washington, d.c.", "uae": "united arab emirates", "ussr": "soviet union", "eu": "european union", "un": "united nations"}


def _alias(s):
    s = s.strip().rstrip("?. ")
    return _ALIASES.get(s.lower(), s)

TIME_VERB_LEX = set("""end start begin attack die win lose fall happen occur invade sign land open close surrender collapse launch found establish
born die dies ends starts begins happens finish finishes stop stops break erupt declare retire resign marry divorce graduate join leave arrive depart
release publish premiere debut form dissolve merge split crash sink explode strike bomb liberate capture conquer independence independent""".split())
WH = r"(?:who|whom|what|which|when|where|why|how)"
AUX = r"(?:did|does|do|was|were|is|are|has|have|had|can|could|will|would)"
_norm = lambda s: re.sub(r"\s+", " ", s.strip().rstrip("?.! ")).strip()



VERB_LEX = set("""work works worked fall falls fell collapse collapsed happen happens happened start started end ended begin began grow grows grew
affect affects cause causes caused reduce reduces lower lowers increase increases produce produces form forms formed die died win won lose lost rise rose
decline declined fail failed spread spreads move moves change changes changed function functions operate operates matter matters exist exists occur occurs
help helps hurt hurts kill kills prevent prevents treat treats cure cures develop develops evolve evolved appear appeared disappear disappeared
become became get got make makes made do does did use uses used need needs mean means look looks seem seems feel feels taste tastes float floats
sink sinks fly flies burn burns melt melts boil boils freeze freezes rust rusts shine shines glow glows orbit orbits rotate rotates spin spins
blue red green hot cold wet dry heavy light salty sweet dark bright important dangerous expensive popular""".split())


def _split_svo(rest: str):
    """'the roman empire fall' → ('roman empire', 'fall', ''); 'aspirin reduce pain' → ('aspirin', 'reduce', 'pain').
    The verb is the first known verb after the first word; otherwise the last word."""
    words = rest.split()
    if len(words) < 2:
        return rest, "", ""
    for i in range(1, len(words)):
        if words[i] in VERB_LEX:
            return " ".join(words[:i]), words[i], " ".join(words[i + 1:])
    return " ".join(words[:-1]), words[-1], ""

def understand(text: str) -> Question:
    u = _understand(text)
    fr = getattr(_understand, "_frame", None)
    if fr:
        u.extra = dict(u.extra or {}, **fr)
    # a leading article is never part of a subject ("how does a transformer work" → transformer)
    if u.subject and u.type not in ("arithmetic", "conversion", "out_of_scope") and u.subject.lower().strip() not in _ALIASES:
        stripped = re.sub(r"^(?:the|a|an)\s+", "", u.subject.strip())
        if stripped and stripped != u.subject and len(stripped.split()) >= 1:
            u.subject = stripped                                  # "the fed" stays: it is an alias key
    return u


def _understand(text: str) -> Question:
    _understand._frame = {}
    q = _norm(text); ql = q.lower()
    # typo-tolerant "tell about" and filler words: "tell abot nvidia", "info nvidia pls", "hey what is gravity"
    ql = re.sub(r"^(?:tel{1,2}|tele)\s*(?:me|us)?\s*(?:more)?\s*(?:ab?o?u?t|abou+t|bout|abt)\s+", "tell me about ", ql)
    if re.match(r"^(?:abot|abut|aboout|abt)\s", ql):
        ql = re.sub(r"^\S+\s+", "about ", ql)
    # stuck question words: "what isamazon", "whois kennedy", "whatsgravity"
    ql = re.sub(r"^(what|who|where|when|how|why)\s*(is|are|was|were|s)\b\s*", lambda m: f"{m.group(1)} {'is' if m.group(2) == 's' else m.group(2)} ", ql)
    ql = re.sub(r"^(what|who)\s*'?s\s+", r"\1 is ", ql)
    m0 = re.match(r"^(what|who)\s+(is|are)([a-z]{3,})(\b.*)$", ql)        # "what isamazon": a stuck 'is' before a name
    if m0 and not re.match(r"^(?:is|are)(?:land|lands|sue|sues|otope|otopes|rael|raeli|lam|lamic|olat|aiah|chia|chemia|obar|omer|a\b|ea\b|eal|ena|ert)", m0.group(2) + m0.group(3)):
        ql = f"{m0.group(1)} {m0.group(2)} {m0.group(3)}{m0.group(4)}"
    ql = re.sub(r"^(?:hey|hi|hello|ok|so|please|pls|plz|info|information)[,!]?\s+", "", ql)
    m0 = re.match(r"^(.+?)[\s,]+(who|what)\s+(is|are|was)\s*\??$", ql)                 # "zohran mamdani who is" -> "who is zohran mamdani"
    if m0:
        ql = f"{m0.group(2)} {m0.group(3)} {m0.group(1)}"
    ql = re.sub(r"\s+(?:please|pls|plz|thanks|thx)\W*$", "", ql)
    # ---- request frames people put around a question: the frame sets intent/style, the core is parsed as usual
    frame = {}
    m0 = re.search(r"\s+(?:in simple terms|in plain english|in layman'?s terms|simply|briefly|in short|in one sentence|in detail|in depth|like i'?m (?:five|5|a child)|for a beginner|for dummies|step by step)\s*\??$", ql)
    if m0:
        frame["style"] = m0.group(0).strip(" ?"); ql = ql[:m0.start()].strip()
    m0 = re.match(r"^(?:can you |could you |would you |i (?:want|need|would like) (?:you )?to |i'?d like (?:you )?to )?(write|draft|compose|generate|create|make|produce|rewrite|rephrase|paraphrase|translate|recommend|suggest|advise|what (?:is|are) the best|which (?:is|are) the best|best|should i|do you think i should|help me (?:write|draft|choose|decide|pick))\b\s*(.*)$", ql)
    if m0:
        verb, rest = m0.group(1), m0.group(2).strip(" ?")
        kind = "translation" if verb.startswith("translate") else ("recommendation" if re.match(r"(?:recommend|suggest|advise|what|which|best|should|do you|help me (?:choose|decide|pick))", verb) else "generation")
        if not (kind == "generation" and re.match(r"^(?:a |an |the )?(?:list|table|summary|overview|comparison|chart)\b", rest)):
            return Question("out_of_scope", q, subject=rest, extra={"kind": kind, "verb": verb, **frame})
    m0 = re.match(r"^(?:can you |could you |please )?(?:make|create|give me|generate|produce|build)\s+(?:a |the )?(list|table|summary|overview|comparison)\s+(?:of|about|on)\s+(.+)$", ql)
    if m0:
        kind, core = m0.group(1), m0.group(2).strip(" ?")
        frame["intent"] = "summarize" if kind in ("summary", "overview") else kind
        ql = ("list of " + core) if kind in ("list", "table") else ("compare " + core if kind == "comparison" else "tell me about " + core)
    m0 = re.match(r"^(?:can you |could you |please )?(explain|describe|summarize|summarise|outline|clarify|elaborate on|give (?:me )?(?:an? )?(?:overview|summary|introduction|rundown|breakdown) (?:of|on|about)|(?:what are the )?key facts (?:about|on|of)|facts about|overview of|summary of|introduction to|teach me(?: about)?|i want to (?:know|learn|understand)(?: about)?|help me understand|what do you know about|what can you tell me about)\s+(?:to me\s+)?(.+)$", ql)
    if m0:
        verb, core = m0.group(1), m0.group(2).strip(" ?")
        frame["intent"] = "summarize" if verb.startswith(("summar", "outline", "give", "key", "facts", "overview", "summary")) else "explain"
        core = re.sub(r"^(?:how|why|what)\s+", lambda mm: mm.group(0), core)
        if re.match(r"^(?:how|why|what|who|when|where)\b", core):
            ql = core                                             # "explain how vaccines work" → parse "how vaccines work"
        else:
            ql = "tell me about " + re.sub(r"^(?:the |a |an )", "", core)
    _understand._frame = frame
    q = ql if ql != q.lower() else q
    # ---- exact / local types first
    if re.fullmatch(r"[\d\s\.\+\-\*/×x÷\^%\(\)√,]+", ql) and re.search(r"\d", ql) and re.search(r"[\+\-\*/×x÷\^%√]", ql):
        return Question("arithmetic", q, extra={"expr": q})
    if re.match(r"(?:the )?(?:square root of|sqrt|cube root of)\s+[\d\.]+$", ql):
        return Question("arithmetic", q, extra={"expr": ql})
    m = re.match(r"(?:what is|what's|calculate|compute|evaluate|solve)\s+(.+)$", ql)
    if m and re.search(r"\d", m.group(1)) and (re.search(r"[\+\-\*/×x÷\^%√]|percent|squared|cubed|square root|times|plus|minus|divided|multiplied", m.group(1))):
        return Question("arithmetic", q, extra={"expr": m.group(1)})
    if re.search(r"\d", ql) and re.search(r"percent|squared|cubed|square root|cube root|times|plus|minus|divided|multiplied|% of", ql) \
            and not re.search(r"\b(who|when|where|why|how many|how much|had|have|bought|gave|sold)\b", ql) and arithmetic(ql) is not None:
        return Question("arithmetic", q, extra={"expr": ql})
    m = re.match(r"(?:what is|what's|convert|how many|how much)?\s*(-?[\d\.,]+)\s*([a-z°/]+)\s+(?:in|to|into)\s+([a-z°/]+)$", ql)
    if m:
        return Question("conversion", q, extra={"value": m.group(1), "from": m.group(2), "to": m.group(3)})
    m = re.match(r"^how many\s+([a-z°/]+)\s+(?:are |is )?(?:there )?in\s+(?:a|an|one|1)\s+([a-z°/]+)\??$", ql)
    if m:
        return Question("conversion", q, extra={"value": "1", "from": m.group(2), "to": m.group(1)})
    m = re.match(r"^how\s+(?!to\b|do\b|does\b|did\b|is\b|are\b|was\b|were\b|can\b|many\b|much\b|far\b|long\b|old\b|has\b|have\b)(.+?)\s+(works?|functions?|operates?|happens?|forms?|develops?|spreads?|grows?|evolved|started|began)\??$", ql)
    if m:
        return Question("manner", q, subject=m.group(1).strip(), action=m.group(2), patient="", shape=SHAPES["manner"])
    # "how to lower blood pressure", "steps to file taxes", "what should i do if i miss a dose": a procedure
    m = re.match(r"^(?:how (?:to|do i|do you|can i|should i|do we)|(?:what are the )?steps to|what should (?:i|one|you) do (?:if|when)|what to do (?:if|when|about)|ways to|how can (?:i|you|one))\s+(.+)$", ql)
    if m:
        core = re.sub(r"^(?:i|you|we|one)\s+", "", m.group(1).strip(" ?"))
        return Question("manner", q, subject=core, action="", patient="", extra={"procedure": True}, shape=SHAPES["manner"])
    # "pros and cons of X", "advantages of X", "types of X", "history of X", "causes of X", "uses of X" → an aspect of X
    m = re.match(r"^(?:what (?:is|are) )?(?:the )?(pros and cons|advantages and disadvantages|advantages|benefits|pros|upsides|disadvantages|drawbacks|cons|downsides|risks|dangers|side effects|types|kinds|forms|history|timeline|origin|origins|causes|effects|consequences|uses|applications|symptoms|signs|treatment|treatments|purpose|function|functions|importance|impact|role|future|structure|components|ingredients|meaning|significance|limitations|criticism|criticisms|controversies)\s+(?:of|for|about|behind)\s+(?:the\s+)?(.+?)\??$", ql)
    if m and not re.search(r"\b(?:between|versus|vs)\b", m.group(2)):
        attr, subj = m.group(1), m.group(2).strip()
        if attr in ("history", "timeline", "origin", "origins"):
            return Question("trend", q, subject=subj, extra={"verb": "history", "years": 0}, shape=SHAPES["quantity"])
        alts = {"pros and cons": ["advantage", "benefit", "disadvantage", "drawback", "risk"], "advantages and disadvantages": ["advantage", "benefit", "disadvantage", "drawback"],
                "pros": ["advantage", "benefit"], "upsides": ["advantage", "benefit"], "cons": ["disadvantage", "drawback", "risk"], "downsides": ["disadvantage", "drawback", "risk"],
                "types": ["type", "kind", "form", "class", "categor"], "kinds": ["type", "kind", "form"], "forms": ["form", "type"], "causes": ["cause", "due to", "because", "result of", "driven by"],
                "effects": ["effect", "impact", "consequence", "led to", "result"], "consequences": ["consequence", "effect", "led to"], "uses": ["used", "use", "application"], "applications": ["application", "used"],
                "symptoms": ["symptom", "sign"], "signs": ["sign", "symptom"], "treatments": ["treat", "therapy"], "treatment": ["treat", "therapy"], "functions": ["function", "role"]}.get(attr, [attr.rstrip("s")])
        return Question("aspect", q, subject=subj, extra={"attribute": attr, "alts": alts}, shape=SHAPES.get("aspect", "sentences in X's article about the attribute"))
    m = re.match(r"^(?:which|what) (?:is|one is|'s) (?:better|best|faster|cheaper|safer|healthier|stronger|more \w+)[,:]?\s+(.+?)\s+or\s+(.+?)\??$", ql) or re.match(r"^(.+?)\s+or\s+(.+?)[,:]?\s+(?:which|what) (?:is|one is) (?:better|best|faster|cheaper|safer)\??$", ql)
    if m:
        return Question("compare", q, subject=_alias(m.group(1).strip()), patient=_alias(m.group(2).strip()), extra={"judgement": True}, shape=SHAPES["definition"])
    m = re.match(r"^(?:what|which)\s+(foods?|fruits?|vegetables?|drinks?|plants?|animals?|materials?|metals?|countries|cities)\s+(?:are|is)\s+(?:rich in|high in|a good source of|sources? of|low in|free of)\s+(.+?)\??$", ql)
    if m:
        return Question("aspect", q, subject=m.group(2).strip(), extra={"attribute": "food", "alts": ["food", "source", "rich", "found in", "dietary"]}, shape=SHAPES.get("aspect", "sentences in X's article about the attribute"))
    m = re.match(r"^what (?:is|are|was|were)\s+(.+?)\s+(?:known|famous|notable|best known)\s+for\??$", ql)
    if m:
        return Question("aspect", q, subject=m.group(1).strip(), extra={"attribute": "known for", "alts": ["known for", "famous for", "notable for", "best known", "renowned"]}, shape=SHAPES.get("aspect", "sentences in X's article about the attribute"))
    # trend: "analyze new york rent price increasing over last 5 years", "how has nvidia revenue changed since 2019",
    # "inflation trend in spain over the past decade"
    m = re.match(r"^(?:(?:please\s+)?(?:analy[sz]e|show|chart|plot|describe|explain|track)\s+)?(?:how\s+(?:has|have|did|does|do|is|are)\s+)?(?:the\s+)?(?:trend (?:of|in)\s+)?(.+?)\s+(?:(?:is|are|has been|have been|was|were)\s+)?\b(increas\w*|ris\w*|grow\w*|declin\w*|fall\w*|drop\w*|chang\w*|trend\w*|evol\w*|develop\w*|over time|dynamics?|history)\s*(?:over|in|during|for|since)?\s*(?:the\s+)?(?:last|past|recent)?\s*(\d+)?\s*(years?|decades?|months?|\d{4})?\s*\??$", ql)
    if m and len(m.group(1).split()) >= 1 and not re.match(r"^(?:why|who|when|where|what|which|summar|explain|describe)", m.group(1).strip()):
        head = m.group(1).strip()
        head = re.sub(r"\s+(?:price|prices|rate|rates|level|levels|cost|costs)$", lambda mm: mm.group(0), head)
        n = int(m.group(3)) if m.group(3) else (10 if (m.group(4) or "").startswith("decade") else 0)
        if m.group(4) and re.fullmatch(r"\d{4}", m.group(4)):
            n = max(1, 2026 - int(m.group(4)))
        elif m.group(3) and int(m.group(3)) > 1900:                   # "since 2019" captured as the number
            n = max(1, 2026 - int(m.group(3)))
        return Question("trend", q, subject=head, extra={"verb": m.group(2), "years": n}, shape=SHAPES["quantity"])
    if re.search(r"\b(days?|weeks?|months?|years?)\s+(between|from|until|till|since|ago|after|before)\b|\bwhat day (of the week )?(was|is|will)\b|\bhow long ago\b|\bhow old (?:am i|is someone|would|will|was i)\b", ql):
        return Question("date", q, extra={})
    m = re.match(r"(?:how many (letters|characters|vowels|consonants|words)\s+(?:are |is )?(?:there )?in\s+['\"]?(.+?)['\"]?|spell\s+['\"]?(\w+)['\"]?\s*(backwards?|in reverse)?|reverse\s+(?:the word\s+)?['\"]?(\w+)['\"]?)$", ql)
    if m:
        return Question("counting", q, extra={"what": m.group(1), "target": m.group(2) or m.group(3) or m.group(5), "reverse": bool(m.group(4) or m.group(5))})
    m = re.match(r"(?:what (?:does|do)\s+['\"]?(\w[\w\-]*)['\"]?\s+mean|(?:define|definition of|meaning of)\s+['\"]?(\w[\w\-]*)['\"]?|(?:a |an |the )?(synonym|antonym|opposite)s?\s+(?:of|for)\s+['\"]?(\w[\w\-]*)['\"]?|another word for\s+['\"]?(\w[\w\-]*)['\"]?)$", ql)
    if m:
        kind = "synonym" if m.group(5) else (m.group(3) or "meaning")
        kind = "antonym" if kind == "opposite" else kind
        return Question("dictionary", q, subject=m.group(1) or m.group(2) or m.group(4) or m.group(5), extra={"kind": kind})
    if re.search(r"\d", ql) and re.search(r"\b(have|had|has|gave|give|bought|buy|lost|lose|sold|sell|ate|eat|spent|spend|earned|earn|received|receive|left|remain|total|altogether|each|per)\b", ql) and re.search(r"\bhow (many|much)\b", ql):
        return Question("wordproblem", q, extra={})
    # ---- retrieval types
    # instances of a class: "websites for jobseekers", "examples of antibiotics", "what are some sorting algorithms", "list of X"
    m = re.match(r"(?:(?:what are|name|give me|show me|list)\s+(?:some|a few|the main|the most popular|examples? of|a list of)?\s*|examples? of\s+|(?:a )?list of\s+|(?:which|what)\s+)?(.+?s|.+?(?:website|service|site|tool|platform|app|drug|medication|language|algorithm|compan(?:y|ies))s?)\s+(?:for|used for|to)\s+(.+)$", ql) \
        or re.match(r"(?:what are(?: some| the)?|name(?: some)?|give me(?: some)?|list(?: of)?|examples? of|some)\s+(.+?s)$", ql)
    if m and not re.search(r"\b(?:is|was|does|did|who|how|why|when|where|population|capital)\b", ql):
        cls = m.group(1).strip(); purpose = m.group(2).strip() if m.lastindex and m.lastindex >= 2 and m.group(2) else ""
        return Question("instances", q, subject=cls, patient=purpose, shape="articles whose lead says the thing is a <class> (for <purpose>)")
    m = re.match(r"(?:how (?:does|do|would|can|might)\s+(.+?)\s+(?:affect|influence|impact|act on|interact with|work in|regulate)\s+(?:the\s+)?(.+)|(?:what (?:is|are)\s+)?(?:the\s+)?(?:effects?|role|influence|impact|function) of\s+(.+?)\s+(?:on|in|upon)\s+(?:the\s+)?(.+)|what does\s+(.+?)\s+do (?:to|in|for)\s+(?:the\s+)?(.+))$", ql)
    if m:
        g = [x for x in m.groups() if x]
        return Question("pathway", q, subject=_alias(g[0]), patient=_alias(g[1]), shape="facts about X that reach Y, directly or through one intermediate")
    m = re.match(r"(?:what (?:is|are|was)\s+)?(?:the\s+)?(?:side[- ]effects?|adverse effects?|risks?|benefits?|uses?|symptoms?|causes?|mechanism|dosage|dose|treatment|indications?|contraindications?)\s+(?:of|for)\s+(?:the\s+)?(.+)$", ql) \
        or re.match(r"(?:what (?:is|are)\s+)?(.+?)(?:'s)?\s+(?:side[- ]effects?|adverse effects?|risks?|benefits?|uses|symptoms|mechanism|dosage|dose|indications?|contraindications?)$", ql)
    if m:
        attr = re.search(r"side[- ]effects?|adverse effects?|risks?|benefits?|uses?|symptoms?|causes?|mechanism|dosage|dose|treatment|indications?|contraindications?", ql).group(0)
        attr = {"side effect": "side effects", "side-effects": "side effects", "adverse effect": "side effects", "adverse effects": "side effects", "use": "used", "uses": "used"}.get(attr, attr)
        return Question("aspect", q, subject=_alias(m.group(1)), extra={"attribute": attr}, shape=SHAPES["quantity"])
    m = re.match(r"(?:who\s+(?:is|was|are)\s+)?(?:the\s+)?(ceo|chief executive(?: officer)?|president|founder|founders|owner|owners|head|chairman|chairwoman|chair|mayor|governor|director|leader|prime minister|king|queen)\s+of\s+(?:the\s+)?(.+?)\??$", ql)
    if m:
        who, subj = m.group(1), _alias(m.group(2))
        attr = {"ceo": "chief executive", "chief executive": "chief executive", "chief executive officer": "chief executive", "founders": "founded", "founder": "founded", "owners": "owner"}.get(who, who)
        return Question("aspect", q, subject=subj, extra={"attribute": attr}, shape="the sentence in X's article that names its " + who)
    m = re.match(r"^(.+?)\s+(?:in|for|during)\s+(?:the\s+year\s+)?((?:19|20)\d\d)\??$", ql)
    if m and not re.search(r"\b(?:events?|happened|happenings)\b", ql):
        # "us cpi inflation in 2022", "nvidia revenue in 2023": the subject's sentence that carries that year
        return Question("aspect", q, subject=_alias(m.group(1)), extra={"attribute": m.group(2), "year": m.group(2)}, shape="the sentence about X that states the year's value")
    m = re.match(r"(?:(?:what|which)\s+(?:were|are|was)\s+(?:the\s+)?)?(?:(?:prominent|major|main|most|important|key|notable|significant|historical|historic|political|big|biggest|world|the)\s+)*(?:events?|happenings|things that happened|news)\s+(?:in|of|during|from)\s+(?:the\s+year\s+)?(.+?)\??$", ql) \
        or re.match(r"what\s+happened\s+(?:in|during)\s+(?:the\s+year\s+)?(.+?)\??$", ql)
    if m:
        return Question("aspect", q, subject=_alias(m.group(1)), extra={"attribute": "events"}, shape="the year/place article's events, or the '<X> in …' articles")
    m = re.match(r"(?:what|which)\s+(?:countries|states|nations|provinces|regions|cities|seas|oceans)\s+(?:border|borders|bordering|neighbou?rs?|are adjacent to|are next to|surround|touch)\s+(?:with\s+|on\s+|to\s+)?(?:the\s+)?(.+?)\??$", ql) \
        or re.match(r"(?:what|which|who)\s+(?:does|do|did)\s+(?:the\s+)?(.+?)\s+(?:border|neighbou?r)(?:\s+(?:with|on))?\??$", ql) \
        or re.match(r"(?:what (?:is|are)\s+)?(?:the\s+)?(?:borders?|neighbou?rs?|neighbou?ring countries)\s+of\s+(?:the\s+)?(.+?)\??$", ql)
    if m:
        return Question("aspect", q, subject=_alias(m.group(1)), extra={"attribute": "border"}, shape="passage in the article about X that states what it borders")
    m = re.match(r"(?:what (?:is|are)\s+)(.+?)\s+(?:used for|for|good for|prescribed for|taken for)$", ql)
    if m:
        return Question("aspect", q, subject=_alias(m.group(1)), extra={"attribute": "used"}, shape=SHAPES["quantity"])
    ATTR = r"(population|area|capital|height|length|size|elevation|altitude|depth|width|number of inhabitants|gdp per capita|gdp|density|age|distance|speed|weight|temperature|currency|language|mayor|president|governor|" \
           r"net income|net profit|operating cash flow|cash flow|free cash flow|gross margin|gross profit|operating income|revenue|revenues|sales|turnover|profit|earnings|eps|debt|total debt|long-term debt|cash|assets|total assets|liabilities|equity|market capitalization|market cap|valuation|market share|employees|headcount|dividend|dividends|r&d|research and development|capex|capital expenditure|backlog|guidance|inflation|unemployment|interest rate|" \
           r"half-life|bioavailability|dose|dosage|maximum dose|elimination half-life|boiling point|melting point|atomic number|atomic mass|molar mass|density|calories|protein|fat|carbohydrates|fiber|potassium|magnesium|calcium|sodium|iron|vitamin c|vitamin d)"
    m = re.match(r"(?:what(?: is|'s| was)?\s+)?(?:the\s+)?" + ATTR + r"\s+(?:of|in)\s+(?:the\s+)?(.+)$", ql)
    attr, subj = (m.group(1), m.group(2)) if m else (None, None)
    weak = False
    if not m:
        m = re.match(r"(?:what(?: is|'s| was)?\s+)?(.+?)(?:'s)?\s+" + ATTR + r"$", ql)
        if m and (m.group(1).strip() in ("is", "are", "was", "were", "what", "the", "a", "an", "about", "define", "explain", "describe") or m.group(1).strip().endswith(("tell me about", "about", "overview of"))):
            m = None                                                      # "what is magnesium" is a definition, not "<is>'s magnesium"
        if m:
            attr, subj = m.group(2), m.group(1); weak = True              # "<anything> <attribute>": the bank may know better
    if not m:
        m = re.match(r"how many (?:people|inhabitants|residents)\s+(?:live|are there|are)\s+in\s+(?:the\s+)?(.+)$", ql)
        if m:
            attr, subj = "population", m.group(1); weak = False
    if not m:
        m = re.match(r"how (?:many|much)\s+" + ATTR + r"\s+(?:does|do|did|has|have)\s+(.+?)\s+(?:have|has|employ|earn|make|hold|own)\??$", ql)
        if m:
            attr, subj = m.group(1), m.group(2); weak = False            # "how many employees does tesla have"
    if m:
        subj = _alias(re.sub(r"^(?:of|for|the)\s+", "", subj.strip()))           # "revenue of nvidia" parsed the other way round
        kind = "place" if attr == "capital" else ("identity" if attr in ("mayor", "president", "governor") else "quantity")
        return Question(kind, q, subject=subj, extra={"attribute": attr, **({"weak": True} if weak else {})}, shape=SHAPES["quantity"] if kind == "quantity" else SHAPES[kind])
    m = re.match(r"(?:how far(?: is it)?|(?:what is |what's )?(?:the )?distance)\s+(?:from|between)\s+(.+?)\s+(?:to|and)\s+(.+)$", ql)
    if m:
        return Question("distance", q, subject=_alias(m.group(1)), patient=_alias(m.group(2)), extra={"attribute": "distance"}, shape=SHAPES["distance"])
    m = re.match(r"(?:what|which|who)\s+(?:are|were)\s+the\s+(.+?)\s+of\s+(.+)$|(?:name|list)\s+(?:the\s+)?(.+?)\s+of\s+(.+)$", ql)
    if m:
        return Question("list", q, subject=m.group(2) or m.group(4), extra={"relation": m.group(1) or m.group(3)}, shape=SHAPES["list"])
    m = re.match(r"(?:who|whom)\s+(?:is|was|are|were)\s+(.+)$", ql)
    if m:
        return Question("identity", q, subject=m.group(1), shape=SHAPES["identity"])
    # compare: "what is the difference between X and Y", "X vs Y", "compare X and Y", "how does X differ from Y"
    m = (re.match(r"^(?:what(?:'s| is| are)\s+)?(?:the\s+)?(?:main\s+|key\s+|real\s+)?differences?\s+(?:between\s+|of\s+)?(?:a |an |the )?(.+?)\s+(?:and|vs\.?|versus|from)\s+(?:a |an |the )?(.+?)\??$", ql)
         or re.match(r"^(?:compare|contrast)\s+(?:a |an |the )?(.+?)\s+(?:and|with|to|vs\.?|versus|against)\s+(?:a |an |the )?(.+?)\??$", ql)
         or re.match(r"^how\s+(?:does|do|is|are)\s+(?:a |an |the )?(.+?)\s+differ(?:ent)?\s+from\s+(?:a |an |the )?(.+?)\??$", ql)
         or re.match(r"^(?:a |an |the )?([a-z0-9][a-z0-9' .-]{1,40}?)\s+(?:vs\.?|versus)\s+(?:a |an |the )?([a-z0-9][a-z0-9' .-]{1,40}?)\??$", ql))
    if m and m.group(1).strip() != m.group(2).strip():
        return Question("compare", q, subject=_alias(m.group(1).strip()), patient=_alias(m.group(2).strip()), shape=SHAPES["definition"])
    m = re.match(r"^(.+?)\s+(?:trend|trends|history|dynamics)\s+(?:in|of|for)\s+(.+?)(?:\s+(?:over|in|during|for)\s+(?:the\s+)?(?:last|past|recent)\s+(\d+)?\s*(years?|decades?|months?))?\??$", ql)
    if m:
        n = int(m.group(3)) if m.group(3) else (10 if (m.group(4) or "").startswith("decade") else (5 if m.group(4) else 0))
        return Question("trend", q, subject=f"{m.group(2).strip()} {m.group(1).strip()}", extra={"verb": "trend", "years": n}, shape=SHAPES["quantity"])
    # a sense by context: "nlp in psychology", "python in biology", "mercury in astronomy" — the article about X whose
    # text is about the domain
    m = re.match(r"^(?:what is |what's |tell me about )?(?:a |an |the )?([a-z0-9][a-z0-9' .-]{1,30}?)\s+in\s+(?:the\s+)?(?:field of\s+|context of\s+)?([a-z][a-z -]{2,30})\??$", ql)
    if m and not re.search(r"\d", m.group(2)) and m.group(2).split()[-1] not in ("city", "county", "state", "country", "world") and m.group(1).split()[-1] not in ("born", "made", "built", "founded", "events", "happened"):
        return Question("definition", q, subject=m.group(1).strip(), extra={"context": m.group(2).strip()}, shape=SHAPES["definition"])
    # a bare name or term ("Einstein?", "Marie Curie", "gravity") — up to 4 words, no verb-like function words
    if 1 <= len(ql.split()) <= 4 and not re.search(r"\b(is|are|was|were|do|does|did|can|how|why|when|where|which|what|who|the|of|in|on|to|tell|about|describe|explain|define|me|us)\b", ql) and re.fullmatch(r"[a-z0-9' .-]+\??", ql):
        subj = ql.rstrip("? ").strip()
        kind = "identity" if q.strip()[:1].isupper() else "definition"
        return Question(kind, q, subject=subj, shape=SHAPES[kind], extra={"weak": True} if len(subj.split()) >= 3 else {})   # 3+ bare words may be a shape the bank knows
    # "tell (me) about X", "about X", "X?", "describe X", "explain X", "info on X": identity if X is capitalised in the
    # original (a name), else definition
    m = re.match(r"(?:(?:tell|talk)(?: me| us)?(?: more)? about|about|describe|explain|define|what do you know about|(?:info|information) (?:on|about)|who's|whats|what's)\s+(?:a |an |the )?(.+?)\??$", ql)
    if m and len(m.group(1).split()) <= 6:
        subj = m.group(1)
        orig = re.search(re.escape(subj), q, re.I)
        is_name = bool(orig) and orig.group(0)[:1].isupper() and not q.strip().startswith(orig.group(0))
        return Question("identity" if is_name else "definition", q, subject=subj, shape=SHAPES["identity" if is_name else "definition"])
    m = re.match(r"what\s+(?:is|was|are|were)\s+(?:a |an |the )?(.+)$", ql)
    if m and not re.match(r"(?:the )?(?:name|capital|population|height|length|size|number|date|year|cause|reason|purpose|difference)\b", m.group(1)):
        return Question("definition", q, subject=m.group(1), shape=SHAPES["definition"])
    m = re.match(r"(?:what|which)\s+(?:is|was|are|were)\s+the\s+(capital|population|height|length|size|number|area|price|cost|age|distance|speed|weight|temperature)\s+of\s+(.+)$", ql)
    if m:
        return Question("quantity" if m.group(1) != "capital" else "place", q, subject=m.group(2), extra={"attribute": m.group(1)}, shape=SHAPES["quantity"])
    m = re.match(r"(?:what|which)\s+(?:is|was)\s+(?:the\s+)?(?:bigger|larger|smaller|older|younger|taller|longer|heavier|faster|higher)[,:]?\s+(.+?)\s+or\s+(.+)$", ql) or re.match(r"(?:is|was)\s+(.+?)\s+(?:bigger|larger|smaller|older|younger|taller|longer|heavier|faster|higher)\s+than\s+(.+)$", ql)
    if m:
        return Question("comparison", q, subject=m.group(1), patient=m.group(2), extra={"relation": re.search(r"bigger|larger|smaller|older|younger|taller|longer|heavier|faster|higher", ql).group(0)}, shape=SHAPES["comparison"])
    m = re.match(r"who\s+(?:" + AUX + r"\s+)?(\w+?)(?:ed|d|s)?\s+(?:by\s+)?(.+)$", ql) if not re.match(r"who\s+(?:is|was|are|were)\b", ql) else None
    m2 = re.match(r"who\s+(?:did|does|do)\s+(.+?)\s+(\w+)$", ql)              # who did Tom call → actor Tom, action call, patient ?
    if m2:
        return Question("patient", q, subject=m2.group(1), action=m2.group(2), shape=SHAPES["patient"])
    m = re.match(r"who\s+(\w+)\s+(.+)$", ql)
    if m:
        return Question("agent", q, action=m.group(1), patient=m.group(2), shape=SHAPES["agent"])
    m = re.match(r"(?:what|whom|who)\s+(?:did|does|do|has|have|had)\s+(.+?)\s+(\w+)(?:\s+(?:to|at|with|for|on|in))?$", ql)
    if m:
        return Question("patient", q, subject=m.group(1), action=m.group(2), shape=SHAPES["patient"])
    m = re.match(r"when\s+(?:did|does|do|was|were|is|are|will|can)\s+(.+)$", ql)
    if m:
        # the verb is the first token after the subject that looks like one: "when did world war ii end" →
        # subject 'world war ii', action 'end'; "when did the us attack iran" → 'the us' / 'attack' / 'iran'
        toks = m.group(1).split()
        vi = next((i for i in range(1, len(toks)) if toks[i] in TIME_VERB_LEX or (toks[i].endswith("ed") and len(toks[i]) > 4)), None)
        if vi is None:
            return Question("time", q, subject=_alias(m.group(1)), shape=SHAPES["time"])
        return Question("time", q, subject=_alias(" ".join(toks[:vi])), action=toks[vi], patient=_alias(" ".join(toks[vi + 1:])), shape=SHAPES["time"])
    if not m:
        # no auxiliary: "when ww2 finished", "when us attacked iran", "when did the war end" handled above
        m = re.match(r"when\s+(?:the\s+)?(.+?)\s+(\w+(?:ed|t)|began|ended|finished|started|fell|died|won|lost|happened|occurred|collapsed|surrendered|exploded|erupted|launched|landed|opened|closed)(?:\s+(.+))?\??$", ql)
    if m:
        return Question("time", q, subject=_alias(m.group(1)), action=m.group(2) or "", patient=_alias(m.group(3) or ""), shape=SHAPES["time"])
    m = re.match(r"^(.+?)\s+(?:end|ending|start|starting|beginning)\s+(?:date|year)\??$", ql)
    if m:
        return Question("time", q, subject=_alias(m.group(1)), action="end" if "end" in ql else "start", shape=SHAPES["time"])
    m = re.match(r"where\s+(?:did|does|do|was|were|is|are)\s+(.+?)(?:\s+(born|die|live|located|situated|found|founded|held|based))?$", ql)
    if m:
        return Question("place", q, subject=m.group(1), action=m.group(2) or "", shape=SHAPES["place"])
    m = re.match(r"how\s+(?:many|much)\s+(.+)$", ql)
    if m:
        return Question("quantity", q, subject=m.group(1), shape=SHAPES["quantity"])
    m = re.match(r"why\s+(?:did|does|do|was|were|is|are|will|can)\s+(?:the\s+|an?\s+)?(.+?)\??$", ql)
    if m:
        subj, act, pat = _split_svo(m.group(1))
        return Question("reason", q, subject=subj, action=act, patient=pat, shape=SHAPES["reason"])
    m = re.match(r"how\s+(?:did|does|do|was|were|is|are|will|can)\s+(?:the\s+|an?\s+)?(.+?)\??$", ql)
    if m:
        subj, act, pat = _split_svo(m.group(1))
        return Question("manner", q, subject=subj, action=act, patient=pat, shape=SHAPES["manner"])
    m = re.match(r"(?:did|does|do|has|have|had)\s+(.+?)\s+(\w+)\s+(.+)$", ql)
    if m:
        return Question("yesno", q, subject=m.group(1), action=m.group(2), patient=m.group(3), shape=SHAPES["yesno"])
    m = re.match(r"(?:is|was|are|were)\s+(.+?)\s+(\w+ed|\w+en)\s+by\s+(.+)$", ql)
    if m:
        return Question("yesno", q, subject=m.group(3), action=m.group(2), patient=m.group(1), extra={"voice": "passive"}, shape=SHAPES["yesno"])
    m = re.match(r"(?:is|was|are|were)\s+(.+?)\s+(?:a |an |the )?(.+)$", ql)
    if m:
        return Question("yesno", q, subject=m.group(1), action="be", patient=m.group(2), shape=SHAPES["yesno"])
    m = re.match(r"^(?:the\s+)?([a-z][a-z' -]{2,30}?)\s+(?:of|in)\s+(?:the\s+)?([a-z0-9][a-z0-9' .-]{1,40})$", ql)
    if m and not re.search(r"\b(is|are|was|were|do|does|did|how|why|when|where|which|what|who)\b", ql):
        # "finances of hong kong", "economy of france": a topic of a subject → the topic article if there is one
        return Question("definition", q, subject=ql.strip(), extra={"weak": True, "topic": m.group(1), "of": _alias(m.group(2))}, shape=SHAPES["definition"])
    return Question("unknown", q)


# ------------------------------------------------------------------------------------------------ exact solvers
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg, ast.UAdd: operator.pos, ast.FloorDiv: operator.floordiv}
_FUN = {"sqrt": math.sqrt, "abs": abs, "round": round, "log": math.log, "ln": math.log, "log10": math.log10, "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "exp": math.exp, "floor": math.floor, "ceil": math.ceil, "min": min, "max": max, "pi": math.pi, "e": math.e}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _FUN and not callable(_FUN[node.id]):
        return _FUN[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUN and callable(_FUN[node.func.id]):
        return _FUN[node.func.id](*[_safe_eval(a) for a in node.args])
    raise ValueError("unsupported expression")


def _fmt(x):
    if isinstance(x, float):
        if abs(x - round(x)) < 1e-9 and abs(x) < 1e15:
            return str(int(round(x)))
        return f"{x:.6g}"
    return str(x)


def arithmetic(expr: str):
    e = expr.lower().strip().rstrip("?.= ")
    e = e.replace("×", "*").replace("÷", "/").replace("^", "**").replace(",", "")
    e = re.sub(r"(\d)\s*x\s*(\d)", r"\1*\2", e)
    e = re.sub(r"√\s*\(?([\d\.]+)\)?", r"sqrt(\1)", e)
    e = re.sub(r"(?:the )?square root of\s+([\d\.]+)", r"sqrt(\1)", e)
    e = re.sub(r"(?:the )?cube root of\s+([\d\.]+)", r"((\1)**(1/3))", e)
    e = re.sub(r"([\d\.]+)\s*%\s*of\s*([\d\.]+)", r"(\1/100*\2)", e)
    e = re.sub(r"([\d\.]+)\s*percent of\s*([\d\.]+)", r"(\1/100*\2)", e)
    e = re.sub(r"([\d\.]+)\s*squared", r"(\1**2)", e)
    e = re.sub(r"([\d\.]+)\s*cubed", r"(\1**3)", e)
    e = re.sub(r"\s*(plus|and)\s*", "+", e); e = re.sub(r"\s*minus\s*", "-", e)
    e = re.sub(r"\s*(times|multiplied by)\s*", "*", e); e = re.sub(r"\s*(divided by|over)\s*", "/", e)
    e = re.sub(r"\bthe\b|\bis\b|\bwhat\b|\bequals?\b", "", e).strip()
    try:
        return _fmt(_safe_eval(ast.parse(e, mode="eval")))
    except Exception:
        return None


_UNITS = {  # to SI base per dimension
    "length": {"m": 1, "meter": 1, "meters": 1, "metre": 1, "metres": 1, "km": 1000, "kilometer": 1000, "kilometers": 1000, "kilometre": 1000, "kilometres": 1000,
               "cm": 0.01, "mm": 0.001, "mi": 1609.344, "mile": 1609.344, "miles": 1609.344, "ft": 0.3048, "foot": 0.3048, "feet": 0.3048, "in": 0.0254, "inch": 0.0254, "inches": 0.0254,
               "yd": 0.9144, "yard": 0.9144, "yards": 0.9144, "nmi": 1852},
    "mass": {"kg": 1, "kilogram": 1, "kilograms": 1, "g": 0.001, "gram": 0.001, "grams": 0.001, "mg": 1e-6, "lb": 0.45359237, "lbs": 0.45359237, "pound": 0.45359237, "pounds": 0.45359237,
             "oz": 0.028349523, "ounce": 0.028349523, "ounces": 0.028349523, "t": 1000, "ton": 1000, "tonne": 1000, "tonnes": 1000, "stone": 6.35029},
    "volume": {"l": 1, "liter": 1, "liters": 1, "litre": 1, "litres": 1, "ml": 0.001, "gal": 3.785411784, "gallon": 3.785411784, "gallons": 3.785411784, "qt": 0.946352946,
               "pt": 0.473176473, "cup": 0.2365882365, "cups": 0.2365882365, "floz": 0.0295735, "tbsp": 0.0147868, "tsp": 0.00492892},
    "time": {"s": 1, "sec": 1, "second": 1, "seconds": 1, "min": 60, "minute": 60, "minutes": 60, "h": 3600, "hr": 3600, "hour": 3600, "hours": 3600, "day": 86400, "days": 86400,
             "week": 604800, "weeks": 604800, "year": 31557600, "years": 31557600},
    "speed": {"m/s": 1, "km/h": 1 / 3.6, "kph": 1 / 3.6, "mph": 0.44704, "knots": 0.514444, "knot": 0.514444},
    "pressure": {"pa": 1, "pascal": 1, "pascals": 1, "hpa": 100, "kpa": 1000, "mpa": 1e6, "bar": 1e5, "bars": 1e5, "mbar": 100, "atm": 101325, "atmosphere": 101325, "atmospheres": 101325, "psi": 6894.757293168, "mmhg": 133.322387415, "torr": 101325 / 760},
    "energy": {"j": 1, "joule": 1, "joules": 1, "kj": 1000, "kilojoule": 1000, "kilojoules": 1000, "cal": 4.184, "calorie": 4.184, "calories": 4.184, "kcal": 4184, "kilocalorie": 4184, "kilocalories": 4184, "wh": 3600, "kwh": 3.6e6, "btu": 1055.05585262, "ev": 1.602176634e-19},
    "power": {"w": 1, "watt": 1, "watts": 1, "kw": 1000, "kilowatt": 1000, "kilowatts": 1000, "mw": 1e6, "megawatt": 1e6, "megawatts": 1e6, "hp": 745.69987158227, "horsepower": 745.69987158227},
    "force": {"n": 1, "newton": 1, "newtons": 1, "kn": 1000, "lbf": 4.4482216152605},
    "data": {"bit": 1, "bits": 1, "byte": 8, "bytes": 8, "kb": 8e3, "kilobyte": 8e3, "kilobytes": 8e3, "mb": 8e6, "megabyte": 8e6, "megabytes": 8e6, "gb": 8e9, "gigabyte": 8e9, "gigabytes": 8e9, "tb": 8e12, "terabyte": 8e12, "terabytes": 8e12, "kib": 8192, "mib": 8 * 2**20, "gib": 8 * 2**30},
}


def conversion(value, u_from, u_to):
    try:
        v = float(str(value).replace(",", ""))
    except ValueError:
        return None
    f, t = u_from.lower(), u_to.lower()
    temps = {"c", "°c", "celsius", "f", "°f", "fahrenheit", "k", "kelvin"}
    if f in temps and t in temps:
        c = v if f[0] in "c°" and "f" not in f else ((v - 32) * 5 / 9 if "f" in f else v - 273.15)
        if f in ("°c", "c", "celsius"): c = v
        out = c if t in ("c", "°c", "celsius") else (c * 9 / 5 + 32 if "f" in t else c + 273.15)
        return f"{_fmt(round(out, 4))} {t.upper() if len(t) <= 2 else t}"
    for dim, table in _UNITS.items():
        if f in table and t in table:
            out = v * table[f] / table[t]
            return f"{_fmt(round(out, 6))} {u_to}"
    return None


def date_math(text):
    ql = text.lower()
    today = date.today()
    dates = []
    for m in re.finditer(r"(\d{4}-\d{2}-\d{2})|(\d{1,2}\s+\w+\s+\d{4})|(\w+\s+\d{1,2},?\s+\d{4})|(\d{1,2}/\d{1,2}/\d{4})", ql):
        s = m.group(0).replace(",", "")
        for fmt in ("%Y-%m-%d", "%d %B %Y", "%d %b %Y", "%B %d %Y", "%b %d %Y", "%m/%d/%Y"):
            try:
                dates.append(datetime.strptime(s, fmt).date()); break
            except ValueError:
                continue
    if "today" in ql or "now" in ql:
        dates.append(today)
    m = re.search(r"(\d+)\s+(days?|weeks?|months?|years?)\s+(from|after|before|ago)", ql)
    if m and dates:
        n = int(m.group(1)); unit = m.group(2).rstrip("s"); sign = -1 if m.group(3) in ("before", "ago") else 1
        base = dates[-1] if m.group(3) != "ago" else today
        days = {"day": 1, "week": 7, "month": 30, "year": 365}[unit] * n * sign
        if unit in ("month", "year"):
            y, mo = base.year, base.month
            total = y * 12 + (mo - 1) + (n * (12 if unit == "year" else 1)) * sign
            try:
                out = base.replace(year=total // 12, month=total % 12 + 1)
            except ValueError:
                out = base + timedelta(days=days)
        else:
            out = base + timedelta(days=days)
        return out.strftime("%A, %d %B %Y")
    if len(dates) >= 2 and re.search(r"between|from|until|till|since|to", ql):
        d = abs((dates[1] - dates[0]).days)
        if "week" in ql:
            return f"{d // 7} weeks and {d % 7} days"
        if "year" in ql or "how old" in ql:
            y = d // 365.25
            return f"{int(y)} years"
        return f"{d} days"
    if re.search(r"what day (of the week )?(was|is|will)", ql) and dates:
        return dates[0].strftime("%A")
    if re.search(r"how old", ql) and len(dates) == 1:
        d = (today - dates[0]).days
        return f"{int(d // 365.25)} years"
    return None


def counting(what, target, reverse=False):
    if not target:
        return None
    t = target.strip()
    if reverse:
        return t[::-1]
    if what in ("letters", "characters"):
        return str(sum(ch.isalpha() for ch in t)) if what == "letters" else str(len(t))
    if what == "vowels":
        return str(sum(ch in "aeiou" for ch in t.lower()))
    if what == "consonants":
        return str(sum(ch.isalpha() and ch not in "aeiou" for ch in t.lower()))
    if what == "words":
        return str(len(t.split()))
    return None


def dictionary(word, kind="meaning", wn=None):
    """WordNet (layer 0): gloss, synonyms, antonyms. `wn` is a gramlab.core.wordnet.WordNet; None → try to build one."""
    if wn is None:
        try:
            from ..core.wordnet import WordNet
            wn = WordNet()
        except Exception:
            return None
    w = word.lower()
    for pos in ("n", "v", "a", "r"):
        offs = wn.synsets(w, pos)
        if not offs:
            continue
        if kind == "meaning":
            glosses = [wn.gloss(pos, o) for o in offs[:3]]
            return "; ".join(g.split(";")[0].strip() for g in glosses if g)
        if kind == "synonym":
            syn = []
            for o in offs[:4]:
                syn += [l.replace("_", " ") for l in wn.lemmas(pos, o) if l.lower() != w]
            return ", ".join(dict.fromkeys(syn)) or None
        if kind == "antonym":
            ants = []
            for o in offs[:4]:
                for sym, off2, pos2 in wn.data[pos, o][2]:
                    if sym == "!":
                        ants += [l.replace("_", " ") for l in wn.lemmas(pos2, off2)]
            if ants:
                return ", ".join(dict.fromkeys(ants))
    return None


_NUMWORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
             "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
             "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "a dozen": 12, "dozen": 12, "half": 0.5}
GAIN = {"bought", "buy", "buys", "received", "receive", "receives", "got", "get", "gets", "found", "find", "finds", "earned", "earn", "earns", "added", "add", "adds", "won", "win", "wins", "picked", "more", "gained", "gain", "gains"}
LOSS = {"gave", "give", "gives", "lost", "lose", "loses", "sold", "sell", "sells", "ate", "eat", "eats", "spent", "spend", "spends", "used", "use", "uses", "broke", "break", "breaks", "paid", "pay", "pays", "donated", "away", "fewer", "less", "removed", "remove", "took", "take", "takes"}


def wordproblem(text):
    """Running total over sentences: the first quantity is the start; later quantities add or subtract by verb polarity;
    'each/per' with two numbers multiplies; 'split/shared among N' divides. Covers the one-unknown arithmetic stories."""
    ql = text.lower().replace("-", " ")
    for w, n in sorted(_NUMWORDS.items(), key=lambda x: -len(x[0])):
        ql = re.sub(rf"\b{w}\b", str(n), ql)
    sents = [x for x in re.split(r"[.;!?]\s*|,\s*|\band\s+(?=\w+\s+\d)|\bthen\s+", ql) if x.strip()]
    total = None; steps = []
    for s in sents:
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
        if not nums or re.search(r"\bhow (many|much)\b", s):
            continue
        if len(nums) >= 2 and (re.search(r"\b(each|per|every|apiece)\b", s) or re.search(r"\d+\s+\w+\s+(?:of|with|containing)\s+\d+", s)):
            v = nums[0] * nums[1]; op = "×"
        elif re.search(r"\b(split|shared|divided|among|between)\b", s) and len(nums) >= 1 and total is not None:
            v = total / nums[-1]; total = v; steps.append(f"÷ {_fmt(nums[-1])}"); continue
        else:
            v = nums[0]; op = None
        words = set(re.findall(r"[a-z]+", s))
        if total is None:
            total = v; steps.append(_fmt(v)); continue
        if words & LOSS and not (words & GAIN):
            total -= v; steps.append(f"− {_fmt(v)}")
        elif words & GAIN or op == "×":
            total += v; steps.append(f"+ {_fmt(v)}")
        else:
            total += v; steps.append(f"+ {_fmt(v)}")
    if total is None or len(steps) < 2:
        return None
    return f"{_fmt(total)}  ({' '.join(steps)})"


def answer_local(text, wn=None):
    """Exact local answer for arithmetic / conversion / date / counting / dictionary / wordproblem, else None."""
    q = understand(text)
    if q.type == "arithmetic":
        return arithmetic(q.extra["expr"])
    if q.type == "conversion":
        return conversion(q.extra["value"], q.extra["from"], q.extra["to"])
    if q.type == "date":
        return date_math(q.text)
    if q.type == "counting":
        return counting(q.extra["what"], q.extra["target"], q.extra["reverse"])
    if q.type == "dictionary":
        return dictionary(q.subject, q.extra["kind"], wn)
    if q.type == "wordproblem":
        return wordproblem(q.text)
    return None


# ------------------------------------------------------------------------------------------------ answer-shape check
CAUSAL = ("because", "due to", "since", "so that", "in order to", "led to", "caused", "as a result", "owing to", "thanks to")
YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b|\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\b")
NUMBER = re.compile(r"\b\d[\d,.]*\b")


def _stem(w):
    w = w.lower()
    for suf in ("ing", "ied", "ies", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def _has(text_l, phrase):
    if not phrase:
        return True
    toks = [t for t in re.findall(r"[a-z0-9]+", phrase.lower()) if t not in ("the", "a", "an", "of")]
    return all(any(_stem(t) == _stem(x) or (len(t) > 4 and x.startswith(t[:5])) for x in text_l) for t in toks)


BIO = re.compile(r"\((?:born|c\.|\d{1,2} \w+ \d{3,4}|\d{3,4}\s*[–-]\s*\d{3,4}|\w+ \d{1,2}, \d{4})|\bborn\b|\b(?:was|is) an? (?:[A-Za-z-]+ ){0,4}(?:politician|statesman|writer|author|poet|actor|actress|singer|musician|composer|painter|scientist|physicist|chemist|biologist|mathematician|engineer|inventor|philosopher|historian|economist|physician|surgeon|general|admiral|officer|soldier|king|queen|emperor|president|prime minister|minister|footballer|player|athlete|boxer|cyclist|driver|coach|manager|journalist|lawyer|judge|priest|bishop|pope|saint|monk|explorer|architect|designer|director|producer|comedian|model|businessman|businesswoman|entrepreneur|activist|revolutionary|leader|nobleman|noblewoman|aristocrat|duke|duchess|prince|princess|baron|count|countess|earl|knight|chief|chess player|rapper|guitarist|drummer|pianist|violinist|conductor|dancer|choreographer|photographer|sculptor|cartoonist|illustrator|novelist|playwright|screenwriter|essayist|critic|translator|linguist|scholar|professor|teacher|educator|nurse|psychologist|psychiatrist|sociologist|anthropologist|archaeologist|geologist|astronomer|botanist|zoologist|naturalist)\b", re.I)


PROFESSIONS = BIO.pattern.split("(?:was|is) an? (?:[A-Za-z-]+ ){0,4}(?:", 1)[1].rsplit(")", 1)[0]
PROFESSION_SET = set(PROFESSIONS.split("|")) | {"man", "woman", "person", "figure", "member", "founder", "owner", "chairman", "chairwoman",
                                                 "ceo", "executive", "official", "diplomat", "ambassador", "governor", "mayor", "senator", "congressman",
                                                 "congresswoman", "representative", "chancellor", "secretary", "commander", "captain", "lieutenant",
                                                 "colonel", "major", "sergeant", "pilot", "astronaut", "sailor", "nun", "rabbi", "imam", "cardinal",
                                                 "theologian", "missionary", "preacher", "pastor", "evangelist", "broadcaster", "presenter", "host",
                                                 "youtuber", "streamer", "influencer", "celebrity", "socialite", "heiress", "heir", "noble", "royal",
                                                 "monarch", "regent", "consort", "empress", "sultan", "shah", "tsar", "khan", "pharaoh", "chieftain",
                                                 "warlord", "samurai", "gladiator", "wrestler", "swimmer", "runner", "sprinter", "gymnast", "skier",
                                                 "skater", "golfer", "jockey", "racer", "cricketer", "rugby", "goalkeeper", "midfielder", "defender",
                                                 "striker", "forward", "pitcher", "catcher", "quarterback", "shooter", "fencer", "rower", "sailor"}
NOT_A_PERSON_NOUNS = {"surname", "name", "disambiguation", "film", "movie", "song", "single", "album", "band", "group", "duo", "trio", "novel", "book",
                      "play", "poem", "village", "town", "city", "river", "lake", "mountain", "genus", "species", "plant", "dog", "horse", "cat", "ship",
                      "brand", "company", "game", "character", "series", "show", "program", "programme", "station", "school", "college", "university",
                      "hospital", "building", "stadium", "airport", "road", "street", "district", "county", "municipality", "parish", "crater", "asteroid",
                      "comet", "software", "language", "cocktail", "beverage", "drink", "dish", "food", "cone", "festival", "award", "medal", "prize",
                      "trophy", "cup", "league", "club", "team", "party", "organisation", "organization", "charity", "foundation", "museum", "library",
                      "park", "square", "bridge", "tower", "monument", "memorial", "statue", "painting", "sculpture", "opera", "symphony", "magazine",
                      "newspaper", "journal", "website", "app", "car", "aircraft", "locomotive", "weapon", "rifle", "missile", "disease", "syndrome",
                      "law", "act", "treaty", "battle", "war", "election", "ward", "constituency", "borough", "suburb", "neighbourhood", "island",
                      "peninsula", "bay", "cape", "glacier", "volcano", "mineral", "chemical", "protein", "gene", "enzyme", "hormone", "drug",
                      "medication", "term", "concept", "theory", "method", "technique", "style", "genre", "unit", "measure", "number", "letter", "word",
                      "phrase", "title", "rank", "position", "office", "event", "ceremony", "tournament", "competition", "race", "match", "season",
                      "episode", "chapter", "volume", "edition", "version", "model", "type", "class", "family", "order", "form", "kind", "sort",
                      "area", "region", "state", "country", "nation", "kingdom", "empire", "republic", "province", "territory", "colony", "settlement",
                      "estate", "manor", "castle", "fort", "palace", "church", "cathedral", "abbey", "temple", "mosque", "shrine", "cemetery", "mine",
                      "mill", "factory", "plant", "farm", "ranch", "vineyard", "winery", "brewery", "distillery", "restaurant", "hotel", "inn", "pub",
                      "bar", "cafe", "shop", "store", "market", "mall", "bank", "firm", "agency", "bureau", "department", "ministry", "council",
                      "committee", "commission", "board", "court", "tribunal", "institute", "academy", "society", "association", "union", "federation",
                      "alliance", "coalition", "movement", "campaign", "project", "programme", "scheme", "plan", "policy", "strategy", "doctrine"}
HEAD = re.compile(r"\b(?:is|was|are|were) (?:an?|the) ((?:[A-Za-z0-9][A-Za-z0-9'-]*[ ,]+){0,7}?)([A-Za-z](?:[A-Za-z'-]*[A-Za-z])?)(?=\s*(?:[,.;:(]|(?:who|that|which|from|in|at|for|and|known|best|born|serving|based|of|with|whose|by|about|under|on|to|as|"
                  r"between|during|after|before|since|until|into|over|owned|named|located|founded|written|directed|produced|released|designed|built|made|used|played|hosted|published|held|established|formed|created|following|starring|featuring|chronicling|depicting|describing|covering|listing|documenting|set|telling)\b|$))", re.I)


def bio_score(text):
    """0: not a person; 1: a date in brackets in the first sentence (people, but also events and animals);
    2: the first sentence's 'X is a/an … <head>' has a person head noun (statesman, physicist, actor …) or says 'born'.
    Judged on the first sentence, so a surname page that lists physicists does not count as a physicist."""
    first = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", text.strip(), maxsplit=1)[0][:260]
    if re.match(r"(?:\d{1,2} [A-Z][a-z]+|[A-Z][a-z]+ \d{1,2}|\d{4})\s*[-–—:]", first):
        return 0                                              # "1 December – Prince Bernhard…": a dated list entry, not a lead
    if re.match(r"(?:The|A|An|This|These|Here)\b", first) and not re.match(r"The (?:Rt\.?|Right|Most|Very|Reverend|Honourable|Hon\.?)\b", first):
        return 0                                              # "The president of Mexico is…", "This is a list of…": not a biography
    m = HEAD.search(first)
    if m:
        head = m.group(2).lower().rstrip("s") if m.group(2).lower() not in PROFESSION_SET else m.group(2).lower()
        head2 = m.group(2).lower()
        if head2 in NOT_A_PERSON_NOUNS or head in NOT_A_PERSON_NOUNS:
            return 0
        # "is a documentary film following American heiress Paris Hilton": the phrase is about the film, not the heiress
        if any(w.lower().rstrip("s") in NOT_A_PERSON_NOUNS or w.lower() in NOT_A_PERSON_NOUNS for w in re.findall(r"[A-Za-z]+", m.group(1))):
            return 0
        if head2 in PROFESSION_SET or head in PROFESSION_SET or (len(head2) >= 6 and head2.endswith(("ist", "ian", "woman", "men", "ess")) and head2 not in ("list", "process", "progress", "access", "success", "business", "address", "witness", "fortress", "princess", "wilderness", "christian", "italian", "canadian")):
            # a company can also be "a producer and distributor": the title-ish subject before the verb must not name one
            subj = first[:m.start()]
            if re.search(r"\b(Films?|Media|Records|Studios?|Pictures|Entertainment|Productions?|Company|Corporation|Inc\.?|Ltd\.?|Group|Band|Orchestra|Label|Television|Network|Publishing|Press|Brothers|Limited|LLC|GmbH|Industries|Motors|Airlines|Bank)\b", subj):
                return 0
            return 2
    # "born" counts only where a biography puts it: in the opening bracket or "X was born" near the start
    if re.search(r"\(\s*born\b|^(?:[^.]{0,80}?)\b(?:was|is) born\b", first[:200]) and not (m and (m.group(2).lower() in NOT_A_PERSON_NOUNS)):
        return 2
    return 1 if BIO.search(first) else 0


def looks_biographical(text):
    return bio_score(text) > 0


def shape_ok(u, title, text):
    """Lexical form of SHAPES: does this passage have the shape an answer to `u` needs? Returns (ok, reason).
    Cheap enough to run on every candidate; the linker-based form lives in the pipeline."""
    tl = text.lower(); words = re.findall(r"[a-z0-9]+", tl)
    first = re.split(r"(?<=[.!?])\s+", text.strip())[0] if text.strip() else ""
    subj = (u.subject or "").lower().strip()
    if u.type in ("definition", "identity"):
        if title and title.lower().strip() == subj:
            return True, "title match"
        if subj and re.search(r"(?:^|[.!?]\s+)(?:the\s+|an?\s+)?" + re.escape(subj) + r"\b[^.!?]{0,40}?\b(?:is|are|was|were)\b", tl[:400]):
            return True, "lead sentence defines X"
        return False, "passage does not define X"
    if u.type in ("agent", "patient", "yesno", "manner"):
        need = [x for x in (u.subject, u.patient) if x]
        if not all(_has(words, x) for x in need):
            return False, "participant missing"
        if u.action and not _has(words, u.action):
            return False, "action missing"
        return True, "participants and action present"
    if u.type == "time":
        return (bool(YEAR.search(text)) and _has(words, u.subject), "subject + date token")
    if u.type == "place":
        ok = _has(words, u.subject) and bool(re.search(r"\b(?:in|at|near|from)\s+[A-Z][a-z]+", text))
        return ok, "subject + located place"
    if u.type == "quantity":
        attr = (u.extra or {}).get("attribute")
        if attr and not _has(words, attr):
            return False, f"no '{attr}' in passage"
        return (_has(words, u.subject) and bool(NUMBER.search(text)), "subject + number")
    if u.type == "aspect":
        attr = (u.extra or {}).get("attribute", "")
        return (_has(words, u.subject) and (_has(words, attr) or (attr == "used" and bool(re.search(r"\b(?:used|treat|treatment|indicated)\b", tl)))), "subject + aspect word")
    if u.type == "distance":
        ok = _has(words, u.subject) and _has(words, u.patient) and bool(re.search(r"\d[\d,.]*\s*(?:km|kilomet|mi\b|miles?)", tl))
        return ok, "both places + a distance"
    if u.type == "reason":
        return (_has(words, u.subject) and any(c in tl for c in CAUSAL), "subject + causal cue")
    return _has(words, u.subject), "subject present"


def pick_by_shape(u, passages):
    """First passage (in rank order) whose shape fits; else the top one, flagged."""
    for p in passages:
        ok, why = shape_ok(u, p.get("title", ""), p.get("text", ""))
        if ok:
            return p, True, why
    return (passages[0] if passages else None), False, "no candidate has the answer shape"
