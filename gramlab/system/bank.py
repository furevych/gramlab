"""Question bank — comprehension that grows from use, without retraining.

`questions.py` understands a question with hand-written shapes. Anything else falls to "unknown" and the search goes
wherever the words lead. The bank is the second pass: labelled *templates* with X for the subject, e.g.

    {"template": "what are the neighbours of X", "type": "aspect", "attribute": "border"}
    {"template": "X sales last year",            "type": "quantity", "attribute": "revenue"}

A template becomes a tolerant regex (X → a lazy group; up to two extra words allowed between template words; typos
of ≤1 edit in words of 5+ letters ignored), so one labelled correction covers its paraphrases. Matching order: the
longest template that fits. Two files: the shipped seed (gramlab/system/data/question_bank.jsonl) and the user's own
(<data>/user/question_bank.jsonl), which `teach_parse` appends to after a check — the captured subject must be an
article (exact title, or a prominent name match) so a mislabel cannot enter.

Confidence reported by `understand_with_bank`: 1.0 regex rule, 0.8 bank template, 0.3 unknown. The teacher loop
(`scripts/teacher_round.py`) uses it to label only what is unsure or wrong.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .questions import Question, SHAPES, _alias

SEED = Path(__file__).parent / "data" / "question_bank.jsonl"
STOP_EXTRA = r"(?:\s+\w+){0,2}?"


def _word_rx(w: str) -> str:
    if w in ("X", "x"):
        return r"(?P<x>.+?)"
    if w in ("Y", "y"):
        return r"(?P<y>.+?)"
    if len(w) >= 5 and w.isalpha():
        # one edit tolerated: any single character may differ or be missing
        alts = [re.escape(w)]
        for i in range(len(w)):
            alts.append(re.escape(w[:i]) + r"\w?" + re.escape(w[i + 1:]))     # one letter wrong or missing
            alts.append(re.escape(w[:i]) + r"\w" + re.escape(w[i:]))           # one letter extra
        return "(?:" + "|".join(dict.fromkeys(alts)) + ")"
    return re.escape(w)


def compile_template(t: str):
    words = t.strip().lower().split()
    parts = [_word_rx(w) for w in words]
    body = r"\s+".join(p + ("" if p.startswith("(?P<x>") else STOP_EXTRA) for p in parts)
    return re.compile(r"^\s*(?:hey|hi|ok|so|please|pls)?[,!]?\s*" + body + r"\s*[?.!]*\s*$", re.I)


class Bank:
    def __init__(self, data_dir: Path | None = None):
        self.entries = []
        self.user_path = (Path(data_dir) / "user" / "question_bank.jsonl") if data_dir else None
        for p in [SEED, self.user_path]:
            if p and p.exists():
                for line in open(p, encoding="utf-8"):
                    if line.strip():
                        e = json.loads(line)
                        if "template" in e and "type" in e:
                            e["_rx"] = compile_template(e["template"])
                            e["_src"] = "seed" if p == SEED else "user"
                            self.entries.append(e)
        self.entries.sort(key=lambda e: -len(e["template"].split()))

    def match(self, text: str):
        """(Question, entry) or None."""
        for e in self.entries:
            m = e["_rx"].match(text)
            if not m:
                continue
            x = (m.groupdict().get("x") or "").strip(" ?.!,'\"")
            y = (m.groupdict().get("y") or "").strip(" ?.!,'\"")
            if "x" in e["template"].lower().split() and len(x) < 2:
                continue
            extra = {k: v for k, v in e.items() if k in ("attribute",) and v}
            q = Question(e["type"], text, subject=_alias(x) if x else e.get("subject", ""), action=e.get("action", ""), patient=y or e.get("patient", ""),
                         extra=extra, shape=SHAPES.get(e["type"], ""))
            return q, e

    def add(self, template: str, type_: str, attribute: str = "", note: str = ""):
        if self.user_path is None:
            raise ValueError("no data dir for the user bank")
        self.user_path.parent.mkdir(parents=True, exist_ok=True)
        e = {"template": template.strip().lower(), "type": type_, "attribute": attribute, "note": note}
        for old in self.entries:
            if old["template"] == e["template"]:
                old.update(e); self._rewrite_user(); return e
        with open(self.user_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
        e["_rx"] = compile_template(e["template"]); e["_src"] = "user"
        self.entries.append(e); self.entries.sort(key=lambda x: -len(x["template"].split()))
        return e

    def _rewrite_user(self):
        rows = [{k: v for k, v in e.items() if not k.startswith("_")} for e in self.entries if e.get("_src") == "user"]
        with open(self.user_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def stats(self):
        return {"seed": sum(1 for e in self.entries if e["_src"] == "seed"), "user": sum(1 for e in self.entries if e["_src"] == "user")}


def templatize(question: str, subject: str) -> str:
    """'what are the neighbours of canada', 'canada' -> 'what are the neighbours of X'."""
    ql = re.sub(r"\s+", " ", question.lower().strip(" ?.!"))
    sl = subject.lower().strip()
    if sl and sl in ql:
        return ql.replace(sl, "X", 1)
    return ql


ATTR_CANON = {"side effects": "adverse", "side effect": "adverse", "adverse effects": "adverse", "adverse reactions": "adverse", "risks": "adverse",
              "ceo": "chief executive", "boss": "chief executive", "head": "chief executive", "leader": "chief executive",
              "profit": "net income", "profits": "net income", "earnings": "net income", "sales": "revenue", "turnover": "revenue", "revenues": "revenue",
              "neighbours": "border", "neighbors": "border", "borders": "border", "symptoms": "deficiency", "founder": "founded", "founding": "founded",
              "headquarters": "headquarters", "size": "area", "inhabitants": "population", "people": "population"}


def canon_attr(a: str) -> str:
    a = (a or "").strip().lower()
    return ATTR_CANON.get(a, a)


_BANK = None


def get_bank(data_dir=None) -> Bank:
    global _BANK
    if _BANK is None or (data_dir is not None and _BANK.user_path != Path(data_dir) / "user" / "question_bank.jsonl"):
        _BANK = Bank(data_dir)
    return _BANK


def understand_with_bank(text: str, data_dir=None):
    """Regex rules first; the bank when they give 'unknown' or no subject. Returns (Question, confidence, how)."""
    from .questions import understand
    u = understand(text)
    weak = u.type == "unknown" or not (u.subject or u.type in ("arith", "convert", "chat")) or bool((u.extra or {}).get("weak"))
    if not weak:
        return u, 1.0, "rule"
    bank = get_bank(data_dir)
    got = bank.match(text)
    if got:
        q, e = got
        literal = [w for w in e["template"].split() if w.lower() not in ("x", "y")]
        if u.type == "unknown" or not u.subject or len(literal) >= 2:
            return q, 0.8, f"bank:{e['_src']}:{e['template']}"
    if u.type != "unknown" and u.subject:
        return u, 0.6, "rule (generic)"
    return u, 0.3, "unknown"
