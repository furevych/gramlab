"""Argument frames: a summary of an essay built from the roles its sentences play.

No generation. Each sentence gets a role from cue patterns (thesis, concession, condition, contrast, example,
evidence, question, conclusion); one sentence per role is chosen with the scores from summarizer.summarize_text; each
is compressed with the same rule set; and the pieces are slotted into a fixed frame:

    The author argues that <thesis>. They concede that <concession>. <condition>. But <contrast>. Evidence: <evidence>.

Every slot carries the source sentence and the rewrite rules that produced it, so a wrong summary points at a wrong
role or a wrong rule, never at a weight nobody can read.
"""
from __future__ import annotations

import re

from .summarizer import compress, CLAIM, PRON, FIRST

# ---------------------------------------------------------------------------------------------------- role cues
CONCESSION = re.compile(r"\b(?:that'?s (?:great|fine|fair|true|good|wonderful|right)|sounds (?:fair|right|reasonable)|i agree|admittedly|granted|to be fair|it is true that|there'?s nothing wrong|fair enough|i (?:do )?(?:like|love|welcome|appreciate) (?:that|this|the idea)|i think that'?s|which is (?:great|fine|good))\b", re.I)
CONDITION = re.compile(r"\b(?:depends on|depending on|as long as|unless|only if|only when|in cases where|when it comes to|the answer is (?:yes|no) (?:if|when)|it depends)\b", re.I)
CONTRAST = re.compile(r"^(?:but|however|yet|still|on the other hand|here'?s my concern|the problem is|the issue is|that said)\b|\b(?:but if|but when|but for|the real (?:danger|risk|problem|concern|question)|is not the (?:danger|risk|problem)|isn'?t the (?:danger|risk|problem))\b", re.I)
CONCERN_WORDS = re.compile(r"\b(?:concern|danger|risk|problem|issue|bug|error|harm|threat|cost|failure|critical|verify|correct|wrong|mistake|safe|unsafe)\b", re.I)
EXAMPLE = re.compile(r"\b(?:for example|for instance|e\.g\.|such as|i (?:recently )?(?:heard|saw|met|read|know) (?:a|an|one|someone|people)|a (?:doctor|friend|colleague|client|nurse|teacher|student) (?:said|told|say)|like when|take the case)\b|[\"“]", re.I)
EVIDENCE = re.compile(r"\b(?:\d[\d,.]*\s*(?:%|percent|million|billion|thousand|years?|people|patients|times)|since \d{4}|in \d{4}|over \d)\b", re.I)
QUESTION_CUE = re.compile(r"\?\s*$")
ANNOUNCE = re.compile(r"^(?:but |and |so )?(?:here'?s (?:my|the) (?:concern|point|problem|thing)|i want to raise a question|let me explain|consider this|think about it)\b[^.]{0,30}[.:]?$", re.I)
IF_CLAUSE = re.compile(r"^(?:if|when)\s+(.+?)(?:,|\.\.\.|…)\s*((?:how|what|who|why|can|could|do|does|is|are|should|would|will|then)\b.+)$", re.I)
LEAD_IN = re.compile(r"^(?:we are talking about|we're talking about|it comes to|you are dealing with|we consider|we look at)\s+", re.I)


def roles_for(sentence: str, idx: int, n: int, para: int, last_para: int) -> dict:
    """Binary role cues for one sentence (a sentence may carry several)."""
    s = sentence.strip()
    return {
        "concession": bool(CONCESSION.search(s)),
        "condition": bool(CONDITION.search(s)) or (IF_CLAUSE.match(s) is not None and not s.endswith("?")),
        "contrast": bool(CONTRAST.search(s)) or (s.endswith("?") and CONCERN_WORDS.search(s) is not None and IF_CLAUSE.match(s) is not None),
        "example": bool(EXAMPLE.search(s)),
        "evidence": bool(EVIDENCE.search(s)),
        "question": bool(QUESTION_CUE.search(s)),
        "conclusion": para == last_para and last_para > 0 and idx >= n - 3,
    }


def _clause(text: str) -> str:
    """A compressed sentence → a clause that fits after 'that' / 'But': no capital, no final stop, no 'The author argues that'."""
    t = text.strip()
    t = re.sub(r"^(?:the author (?:argues|believes|accepts|does not believe|thinks|concedes|asks) (?:that )?)", "", t, flags=re.I)
    t = re.sub(r"^(?:admittedly|granted|to be fair|of course|it is true that|sure|yes)\s*,?\s*", "", t, flags=re.I)
    t = re.sub(r"^the question (?:is|of) (?:whether )?(?=(?:how|what|why|who|when|where)\b)", "", t, flags=re.I)
    t = re.sub(r"^the question is (?:whether )?", "whether ", t, flags=re.I)
    t = t.rstrip(".!")
    if t and t[0].isupper() and not (len(t) > 1 and t[1].isalpha() and t[1].isupper()):
        t = t[0].lower() + t[1:]                                  # keep acronyms (AI, NLP), lowercase ordinary openers
    return t


def _negated_thesis(text: str):
    """'the author does not believe X. Y, that might be.' → ('X', 'Y')  — the not-X-but-Y shape of many theses."""
    m = re.match(r"^(?:the author does not believe (?:that )?)(.+?)\.\s*(.+?)(?:,\s*that might be)?\.?$", text.strip(), re.I)
    if m:
        x = re.sub(r"\s+(?:is|are)\s+(?:the|an?)\s+(?:inherent\s+|real\s+|main\s+)?(?:danger|risk|problem|issue|threat|concern)\s*$", "", m.group(1).strip(), flags=re.I)
        return x, m.group(2).strip()
    return None


def build(result: dict, sents: list, para_of: list) -> dict:
    """result: the dict from summarizer.summarize_text (with 'all' rows and 'items'); sents/para_of: the sentences.
    Returns {"frame", "slots", "why"}; frame is the summary text."""
    rows = result.get("all") or []
    n = len(sents)
    last_para = max(para_of) if para_of else 0
    by_i = {r["i"]: r for r in rows}
    tagged = {i: roles_for(s, i, n, para_of[i], last_para) for i, s in enumerate(sents)}
    claim_ids = [it["i"] for it in result.get("items", []) if it.get("role") == "claim"]
    used = set(claim_ids)

    def pick(role, prefer=None, avoid_claim=True):
        best, best_sc = None, -1e9
        for i, s in enumerate(sents):
            if not tagged[i][role] or (avoid_claim and i in used) or redundant(i):
                continue
            if len(s.split()) < 7 or ANNOUNCE.search(s):          # "But here's my concern." announces, says nothing
                continue
            r = by_i.get(i, {})
            sc = r.get("centrality", 0) + r.get("specificity", 0) * 0.5
            if prefer:
                sc += prefer(i, s)
            if sc > best_sc:
                best, best_sc = i, sc
        return best

    slots = []
    toks = lambda s: set(w for w in re.findall(r"[a-z][a-z'-]+", s.lower()) if len(w) > 3)
    def redundant(i):
        a = toks(sents[i])
        for j in used:
            b = toks(sents[j])
            if a and b and len(a & b) / len(a | b) > 0.35:
                return True
        return False

    # thesis: the claim sentences chosen by summarize_text, compressed together
    thesis_src = [sents[i] for i in sorted(claim_ids)]
    thesis_c, thesis_rules = [], []
    for s in thesis_src:
        c, rules = compress(s); thesis_c.append(c); thesis_rules += rules
    thesis_text = " ".join(thesis_c)
    neg = _negated_thesis(thesis_text)
    if neg:
        frame_thesis = f"The author argues that the danger is not {_clause(neg[0])} but {_clause(neg[1])}."
        thesis_rules = thesis_rules + ["not-X-but-Y shape"]
    elif thesis_text:
        frame_thesis = ("The author argues that " + _clause(thesis_text) + ".") if not re.match(r"^the author", thesis_text, re.I) else thesis_text
    else:
        frame_thesis = ""
    slots.append({"role": "thesis", "text": frame_thesis, "from": thesis_src, "rules": thesis_rules})

    # concession: "that's great" leans on the sentence before it (the example it reacts to)
    ci = pick("concession")
    if ci is not None:
        src = [sents[ci]]
        if PRON.match(sents[ci]) or re.match(r"^(?:actually|well|and|so)?,?\s*(?:i think )?that'?s\b", sents[ci], re.I):
            if ci > 0:
                src = [sents[ci - 1], sents[ci]]; used.add(ci - 1)
        used.add(ci)
        parts, rules = [], []
        for s in src:
            c, r = compress(s); parts.append(_clause(c)); rules += r
        body = "; ".join(parts)
        slots.append({"role": "concession", "text": f"They concede that {body}.", "from": src, "rules": rules})

    # condition: "depends on how critical the project is"
    di = pick("condition", prefer=lambda i, s: 0.5 if CONDITION.search(s) else 0.0)
    if di is not None and di not in used:
        used.add(di)
        c, r = compress(sents[di])
        cl = _clause(c)
        m = re.search(r"\b(depends on .+)$", cl, re.I)
        text = ("It " + m.group(1) + ".") if m else (cl[0].upper() + cl[1:] + ".")
        slots.append({"role": "condition", "text": text, "from": [sents[di]], "rules": r})

    # contrast / concern: the "but" — prefer a sentence with a concern word, in the second half of the text
    ki = pick("contrast", prefer=lambda i, s: (0.6 if CONCERN_WORDS.search(s) else 0) + (0.3 if i > n / 2 else 0) + (0.4 if IF_CLAUSE.match(s) else 0))
    if ki is not None and ki not in used:
        used.add(ki)
        c, r = compress(sents[ki])
        cl = _clause(c)
        m = IF_CLAUSE.match(sents[ki].rstrip("?"))
        if m and sents[ki].rstrip().endswith("?"):
            # "If we are talking about X, how do you verify Y?" → "But for X, Y cannot be verified"
            cond_c, _ = compress(LEAD_IN.sub("", m.group(1)) + ".")
            q_c, r2 = compress(m.group(2) + "?")
            r += r2
            text = f"But for {_clause(cond_c)}, the open question is {_clause(q_c)}."
        else:
            text = ("But " + cl + ".") if not re.match(r"^but\b", cl, re.I) else cl[0].upper() + cl[1:] + "."
        slots.append({"role": "contrast", "text": text, "from": [sents[ki]], "rules": r})

    # evidence: the most specific sentence with a number that is not already used
    ei = pick("evidence", prefer=lambda i, s: 2.0 * by_i.get(i, {}).get("specificity", 0) + 1.0 * len(re.findall(r"\d[\d,.]*\s*(?:%|percent)", s)) + 0.3 * len(re.findall(r"\d[\d,.]*", s)))
    if ei is not None and ei not in used:
        used.add(ei)
        c, r = compress(sents[ei])
        slots.append({"role": "evidence", "text": "Evidence: " + _clause(c) + ".", "from": [sents[ei]], "rules": r})

    order = {"thesis": 0, "concession": 1, "condition": 2, "contrast": 3, "evidence": 4}
    slots = [s for s in slots if s["text"]]
    slots.sort(key=lambda s: order.get(s["role"], 9))
    def trim(text):
        return re.sub(r",?\s+(?:if|when|because|since|although|even if|unless|so that|which)\b[^.]{8,}\.$", ".", text)
    total = sum(len(s["text"].split()) for s in slots)
    if total > 95:
        for sl in slots:
            if sl["role"] in ("contrast", "concession") and len(sl["text"].split()) > 25:
                t2 = trim(sl["text"])
                if t2 != sl["text"]:
                    sl["text"] = t2; sl["rules"] = sl.get("rules", []) + ["trailing clause trimmed (length)"]
    frame = " ".join(s["text"] for s in slots)
    frame = re.sub(r"\s+", " ", frame).strip()
    topic = result.get("condensed", {}).get("topic") or ""
    title = result.get("title") or ""
    if topic and title.rstrip().endswith("?"):
        frame = f"On {topic[0].lower() + topic[1:]}: " + frame          # a question title → "On whether …:"
    elif title:
        frame = f"\u201c{title.strip().rstrip('.')}\u201d \u2014 " + frame   # a statement title is quoted as the piece's name
    roles_found = [s["role"] for s in slots]
    return {"frame": frame, "slots": slots, "roles": roles_found,
            "why": "argument frame — roles by cue patterns (" + ", ".join(roles_found) + "); each slot is a compressed sentence of the text in a fixed slot; no generated words"}
