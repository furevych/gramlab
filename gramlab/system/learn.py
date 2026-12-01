"""Learning from chat — without retraining.

Three things a conversation can teach the system, each with its own acceptance gate:

1. **Relevance** — "for this question, that article was the right one". Stored per normalised question in
   <data>/user/query_memory.json; applied as an override for the same question and, once two *different*
   questions about the same subject agree, as a subject → article memory ("kennedy" → John F. Kennedy) that
   generalises across question forms. A 👎 on a learned answer removes it. Nothing is generalised further than
   that here: question-pattern rules are proposed to a person (see `scan.py`), never auto-applied.

2. **Facts** — a sentence stated or pasted in chat that the index lacks or has stale. Gate (`judge_fact`):
   well-formed (one declarative sentence, subject named, a known relation verb or a number with unit/year, no
   question, no first-person hedge) · not contradicting an accepted fact about the same subject and relation
   unless it carries a later year (then it supersedes; the old line is kept as history) · provenance: a passage
   in the index that contains its content words (→ "supported"), or a source URL (→ "sourced"), or explicit
   confirmation (→ "stated"). Accepted facts live in <data>/user/chat_facts.jsonl and are indexed as the shard
   bm25_chat (one document per subject, tier 3 unless sourced) that synthesis, frames and retrieval read like any
   other shard — so a learned fact shows up with its tier and date, never silently.

3. **Rules** — question shapes it did not understand. Repeated corrections of the same parse are logged as rule
   candidates; a candidate becomes code only after the 12-question scan agrees (regression test), by hand.

Everything is logged to <data>/user/feedback.jsonl (append-only), which is also the training set for a later
reranker fine-tune once it is a few hundred pairs long.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .facts import P as FACT_PATTERNS, NUMBER, SENT

HEDGE_1ST = re.compile(r"^\s*(?:i think|i believe|maybe|perhaps|probably|i guess|imo|afaik|as far as i know)\b", re.I)
YEAR = re.compile(r"\b(1[89]\d\d|20\d\d)\b")
UNIT_OR_YEAR = re.compile(r"\d[\d,.]*\s*(?:%|percent|mg|g|kg|km|mi|miles?|m|cm|ft|hours?|h|days?|years?|million|billion|trillion|bn|people|inhabitants|usd|us\$|\$|€|£)|\b(?:1[89]\d\d|20\d\d)\b", re.I)
GENERIC_VERB = re.compile(r"\b(?:borders?|bordered|neighbou?rs|lies|is located|is situated|became|becomes|serve[sd]? as|was elected|were elected|was appointed|resigned|died|was born|has|have|includes?|contains?|produces?|owns?|operates?|employs?|is headquartered|is based|was founded|was established|is part of|belongs to|is made of|consists of|is used|is known|was named|won|lost|leads?|led|runs?|ran|is the capital|is a member|speaks?|exports?|imports?)\b", re.I)
STOP = set("the a an of in on at to for and or is are was were be been by with from as that this it its into than then".split())


def user_dir(d: Path) -> Path:
    p = d / "user"; p.mkdir(parents=True, exist_ok=True)
    return p


def _norm(q: str) -> str:
    q = q.lower().strip()
    q = re.sub(r"[^\w\s'-]", " ", q)
    return re.sub(r"\s+", " ", q).strip()


# ------------------------------------------------------------------------------------------ feedback log
def log(d: Path, entry: dict) -> dict:
    entry = dict(entry); entry.setdefault("ts", time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(user_dir(d) / "feedback.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def read_log(d: Path, last=200):
    p = user_dir(d) / "feedback.jsonl"
    if not p.exists():
        return []
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return rows[-last:]


# ------------------------------------------------------------------------------------------ relevance memory
class QueryMemory:
    """question → article it should answer with; subject → article once two different questions agree."""

    def __init__(self, d: Path):
        self.path = user_dir(d) / "query_memory.json"
        self.data = {"queries": {}, "subjects": {}}
        if self.path.exists():
            try:
                self.data = json.load(open(self.path, encoding="utf-8"))
            except Exception:
                pass
        self.data.setdefault("queries", {}); self.data.setdefault("subjects", {})

    def save(self):
        json.dump(self.data, open(self.path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def remember(self, question: str, title: str, subject: str = ""):
        k = _norm(question)
        e = self.data["queries"].get(k) or {"title": title, "n": 0, "questions": []}
        if e["title"] != title:
            e = {"title": title, "n": 0, "questions": []}
        e["n"] += 1; e["last"] = time.strftime("%Y-%m-%d")
        self.data["queries"][k] = e
        promoted = None
        if subject:
            s = _norm(subject)
            se = self.data["subjects"].get(s) or {"title": title, "questions": []}
            if se["title"] != title:
                se = {"title": title, "questions": []}
            if k not in se["questions"]:
                se["questions"].append(k)
            se["n"] = len(se["questions"]); se["last"] = e["last"]
            self.data["subjects"][s] = se
            if se["n"] >= 2:
                promoted = (s, title)
        self.save()
        return {"query": k, "title": title, "times": e["n"], "subject_rule": promoted}

    def forget(self, question: str = "", subject: str = ""):
        if question:
            self.data["queries"].pop(_norm(question), None)
        if subject:
            self.data["subjects"].pop(_norm(subject), None)
        self.save()

    def bad_edges(self):
        return {tuple(e) for e in self.data.get("bad_edges", [])}

    def mark_edge(self, a: str, b: str, good: bool):
        """👎 on a path link (a → b) hides it from the analysis path of a; 👍 removes the mark."""
        edges = [tuple(e) for e in self.data.get("bad_edges", [])]
        e = (a, b)
        if not good and e not in edges:
            edges.append(e)
        if good and e in edges:
            edges.remove(e)
        self.data["bad_edges"] = [list(x) for x in edges]
        self.save()
        return len(edges)

    def lookup(self, question: str, subject: str = ""):
        """(title, why) or None. Exact question first; then a subject rule (≥2 questions agreed)."""
        e = self.data["queries"].get(_norm(question))
        if e:
            return e["title"], f"learned: you chose '{e['title']}' for this question ({e['n']}×, last {e.get('last', '')})"
        if subject:
            se = self.data["subjects"].get(_norm(subject))
            if se and se.get("n", 0) >= 2:
                return se["title"], f"learned: '{subject}' means '{se['title']}' ({se['n']} questions agreed)"
        return None


# ------------------------------------------------------------------------------------------ fact gate
def content_words(text: str):
    return [w for w in re.findall(r"[a-z0-9][a-z0-9'-]*", text.lower()) if w not in STOP and len(w) > 2]


def judge_fact(text: str, subject: str = "", source: str = "", confirm: bool = False, index=None, existing=None, page_text: str = None):
    """Decide whether a chat-stated sentence may enter the chat shard. Returns a dict with ok, reasons, status
    (supported | sourced | stated), tier, year, relation, and the superseded fact if any."""
    text = (text or "").strip()
    reasons = []
    sents = SENT.split(text) if hasattr(SENT, "split") else [text]
    sents = [s for s in sents if s.strip()]
    if not text or len(sents) != 1:
        reasons.append("one declarative sentence at a time")
    if "?" in text:
        reasons.append("a question is not a fact")
    if HEDGE_1ST.search(text):
        reasons.append("first-person hedge ('I think…') — state it, or give a source")
    n_words = len(text.split())
    if n_words < 4 or n_words > 60:
        reasons.append("4–60 words")
    subj = (subject or "").strip()
    if not subj:
        m = re.match(r"^((?:[A-Z][\w'.-]*\s?){1,5})", text)
        subj = m.group(1).strip() if m else text.split()[0]
    if subj.lower() not in text.lower():
        reasons.append(f"the subject '{subj}' must be named in the sentence (no pronouns)")
    if re.match(r"^(?:it|he|she|they|this|that|these|those)\b", text, re.I):
        reasons.append("starts with a pronoun — name the subject")
    rel = None
    for name, pat in FACT_PATTERNS.items():
        if pat.search(text):
            rel = name; break
    if rel is None and GENERIC_VERB.search(text):
        rel = "statement"                                          # a plain predicate the fact reader has no slot for yet
    has_num = bool(NUMBER.search(text))
    if rel is None and not has_num:
        reasons.append("no known relation verb (is a / founded / treats / causes / contains / became / …) and no number")
    if has_num and not UNIT_OR_YEAR.search(text) and not re.search(r"\b(?:number|numbers|no\.|code|rank|ranked|ranks|position|isotopes?|protons?|neutrons?|electrons?|atomic|symbol|count|counts|total|totals|score|scored|seats|members|states|countries|employees|species|episodes|chapters|pages|floors|stories|storeys|lanes|wheels|players|goals|points|votes)\b", text, re.I):
        unit_missing = True
    else:
        unit_missing = False
    year = max((int(y) for y in YEAR.findall(text)), default=None)
    # provenance
    status, tier, support = None, 3, []
    if index is not None:
        try:
            words = content_words(text)
            hits = index.search(" ".join(words), k=8) if hasattr(index, "search") else []
            for h in hits:
                i = h if isinstance(h, int) else h[1]
                p = index.passage(i) if hasattr(index, "passage") else None
                if p and sum(1 for w in words if w in p["text"].lower()) >= max(3, int(0.7 * len(words))):
                    support.append(str(p.get("title", "")))
        except Exception:
            pass
    on_page = None
    if page_text:
        words = content_words(text)
        low = page_text.lower()
        on_page = sum(1 for w in words if w in low) >= max(3, int(0.7 * len(words))) if words else False
        # every number in the fact must be on the page as written (3.1 / 3,100 / 3.1%) — the words alone can match a page
        # that states a different figure
        nums = re.findall(r"\d[\d,]*(?:\.\d+)?", text)
        if nums:
            pnums = set(re.findall(r"\d[\d,]*(?:\.\d+)?", page_text))
            pn = {x.replace(",", "") for x in pnums}
            on_page = on_page and all(n.replace(",", "") in pn for n in nums)
    if unit_missing and not (page_text and on_page):
        reasons.append("a number needs a unit or a year")        # unless the source page states it as written
    if page_text and on_page:
        status, tier = "verified by source", 1                    # the fetched page states it
    elif support:
        status, tier = "supported", 2
    elif page_text is not None and on_page is False:
        reasons.append("the source page was fetched but does not state this (its words are not on the page) — check the URL, or confirm that you state it yourself")
    elif re.match(r"https?://\S+", source or ""):
        status, tier = "sourced", 2
    elif confirm:
        status, tier = "stated", 3
    else:
        reasons.append("no passage in the index supports it — add a source URL, or confirm that you state it yourself")
    # contradiction / supersession against accepted facts
    superseded = None
    if rel and existing:
        for old in existing:
            if old.get("superseded") or _norm(old.get("subject", "")) != _norm(subj) or old.get("relation") != rel:
                continue
            same_obj = set(content_words(old["text"])) & set(content_words(text))
            if len(same_obj) >= max(2, len(content_words(text)) // 2):
                continue                                           # same statement, nothing to supersede
            oy = old.get("year")
            if year and (oy is None or year > oy):
                superseded = old                                   # later-dated statement wins; old kept as history
            elif oy and year and year < oy:
                reasons.append(f"an accepted fact about {subj} ({old['text']!r}, {oy}) is later-dated")
            elif not year and not oy and not confirm:
                reasons.append(f"conflicts with an accepted fact about {subj}: {old['text']!r} — add the year, or confirm to replace it")
            elif not year and not oy and confirm:
                superseded = old
    return {"ok": not reasons, "reasons": reasons, "subject": subj, "relation": rel, "year": year, "status": status,
            "tier": tier, "support": support[:3], "superseded": superseded}


# ------------------------------------------------------------------------------------------ chat facts + shard
def facts_path(d: Path) -> Path:
    return user_dir(d) / "chat_facts.jsonl"


def read_facts(d: Path):
    p = facts_path(d)
    if not p.exists():
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def write_facts(d: Path, rows):
    with open(facts_path(d), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def teach(d: Path, text: str, subject: str = "", source: str = "", confirm: bool = False, index=None, page_text: str = None):
    """Judge, then store and rebuild the chat shard. Returns the judgement plus shard stats when accepted."""
    rows = read_facts(d)
    j = judge_fact(text, subject, source, confirm, index, rows, page_text=page_text)
    if page_text is not None and not j["ok"] and confirm and all("source page" in r for r in j["reasons"]):
        j = judge_fact(text, subject, source, True, index, rows, page_text=None)   # the user insists: stored as stated
    log(d, {"kind": "fact", "text": text, "subject": j["subject"], "source": source, "confirm": confirm, "ok": j["ok"], "reasons": j["reasons"], "status": j["status"]})
    if not j["ok"]:
        return j
    if j["superseded"] is not None:
        for r in rows:
            if r is j["superseded"] or (r.get("text") == j["superseded"].get("text") and r.get("subject") == j["superseded"].get("subject")):
                r["superseded"] = True; r["superseded_by"] = text.strip()
    rows = [r for r in rows if not (r.get("text") == text.strip() and r.get("subject") == j["subject"])]
    rows.append({"subject": j["subject"], "text": text.strip(), "relation": j["relation"], "year": j["year"], "source": source,
                 "status": j["status"], "tier": j["tier"], "support": j["support"], "added": time.strftime("%Y-%m-%d %H:%M"), "superseded": False})
    write_facts(d, rows)
    j["shard"] = rebuild(d, rows)
    return j


def forget_fact(d: Path, text: str):
    rows = [r for r in read_facts(d) if r.get("text") != text.strip()]
    write_facts(d, rows)
    return rebuild(d, rows)


def rebuild(d: Path, rows=None):
    """bm25_chat: one document per subject, its live facts in date order (latest first), each sentence tagged with
    its year when it has one — so synthesis shows a learned fact beside Wikipedia's with the tier and the date."""
    from ..retrieval import BM25Index, split_passages
    rows = read_facts(d) if rows is None else rows
    out = d / "bm25_chat"
    live = [r for r in rows if not r.get("superseded")]
    if not live:
        if out.exists():
            for f in out.glob("*"):
                f.unlink()
        return {"facts": 0, "subjects": 0, "passages": 0}
    by_subj = {}
    for r in live:
        by_subj.setdefault(r["subject"], []).append(r)
    pairs = []
    for s, rs in by_subj.items():
        rs.sort(key=lambda r: (-(r.get("year") or 0), r.get("added", "")))
        text = " ".join(r["text"].rstrip(".") + "." for r in rs)
        pairs += [(s, p) for p in split_passages(text, max_words=100, min_words=1) if p.strip()]
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        BM25Index.build(pairs, str(out), log_every=10 ** 9)
    meta = {"name": "chat", "tier": 3, "facts": len(live), "subjects": len(by_subj), "built": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(meta, open(out / "chat.json", "w", encoding="utf-8"), indent=1)
    return {"facts": len(live), "subjects": len(by_subj), "passages": len(pairs), "shard": str(out)}
