"""Synthesis: an answer built from many articles, not one passage.

    passages (distinct articles) → board records per passage → canonical triples (subject, action, object)
    → clusters with *support* (how many articles state it) → rules (disputed negations, differing numbers)
    → ranked statements rendered as plain sentences with their sources.

A statement's weight:  support  ×  aboutness of its participants in the question  ×  verb informativeness,
doubled when it comes from the lead passage of the article titled like the question's subject. "be/have" records
("X is a physicist") are kept but weighted low: they describe, they rarely inform.

Everything here is deterministic and traceable: every sentence in the output points at the articles it came from.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass, field

from .questions import understand, NUMBER

WEAK_VERBS = {"be", "have", "do", "make", "get", "take", "give", "go", "come", "use", "say", "see", "know", "include", "become"}
_DET = re.compile(r"^(?:the|a|an|his|her|their|its|this|that|these|those)\s+", re.I)


def canon(label: str) -> str:
    """Canonical form of an entity label: lowercase, no determiner, no trailing possessive, single spaces."""
    s = _DET.sub("", str(label).strip())
    s = re.sub(r"'s$", "", s)
    return re.sub(r"\s+", " ", s).lower()


def _alias_of(label_c: str, subject_c: str) -> bool:
    """Does this label name the question's subject? Full match, or the subject's last word as a bare surname
    ("einstein" for "albert einstein"), or the subject fully inside the label ("marie curie" in "marie skłodowska curie")."""
    if not subject_c:
        return False
    if label_c == subject_c:
        return True
    sw = subject_c.split()
    if len(sw) > 1 and label_c == sw[-1]:
        return True
    return f" {subject_c} " in f" {label_c} "


@dataclass
class Statement:
    subject: str
    action: str
    obj: str
    status: str                         # asserted | negated
    sources: list = field(default_factory=list)     # (title, sentence) pairs
    weight: float = 0.0
    disputed: bool = False
    shown: dict = field(default_factory=dict)       # canonical -> label as written (most frequent)

    @property
    def support(self):
        return len({t for t, _ in self.sources})


class Synthesizer:
    def __init__(self, index, system, k_articles=16, per_article_words=120, about_model=None):
        self.index, self.system = index, system
        self.k, self.words = k_articles, per_article_words

    # ------------------------------------------------------------------ gathering
    def passages(self, question, subject=None):
        """Top passages from distinct articles; the article titled like the subject (if any) first."""
        from ..retrieval import cut_words
        seen, out = set(), []
        q = question if not subject else f"{subject} {question}"
        subj_l = (subject or "").lower().strip()
        for p in self.index.retrieve(q, k=self.k * 6, max_words=self.words):
            t = str(p.get("title", ""))
            if t in seen:
                continue
            seen.add(t)
            if subj_l and self._namesake(t, p["text"], subj_l):
                continue
            if subj_l and not self._relevant(p["text"], subj_l):
                continue
            out.append(p)
            if len(out) >= self.k:
                break
        if subject:
            lead = None
            key = subject.lower().strip()
            titles = getattr(self.index, "titles", None)
            if titles is not None:
                for i, t in enumerate(titles):
                    if str(t).lower() == key:
                        lead = self.index.passage(i); lead["text"] = cut_words(lead["text"], self.words); lead["index"] = i
                        break
            if lead is not None and str(lead["title"]) not in seen:
                out.insert(0, lead)
            elif lead is not None:
                out.sort(key=lambda p: str(p["title"]) != str(lead["title"]))
        return out

    WORK = re.compile(r"\b(?:is|was) (?:an? |the )?(?:\d{4} )?(?:[A-Za-z-]+ ){0,3}?(?:film|movie|album|song|single|novel|book|series|band|game|episode|play|opera|musical|painting|sculpture|company|magazine|newspaper|label)\b", re.I)

    @staticmethod
    def _namesake(title, text, subj_l):
        """A title that is the subject plus a bracketed disambiguator, or a lead that calls the thing a work/company
        while the subject's own word order says otherwise: 'Einstein (song)', 'Side Effects (2013 film)'."""
        tl = title.lower()
        if "(" in title and tl.split("(")[0].strip() == subj_l:
            return True
        first = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)[0][:220]
        if tl != subj_l and subj_l in tl and Synthesizer.WORK.search(first):
            return True
        return False

    @staticmethod
    def _relevant(text, subj_l, window=600):
        """The subject appears early (in the lead part of the passage) — a cheap stand-in for 'is a main entity' until
        the passage-level aboutness score is exposed."""
        words = [w for w in subj_l.split() if len(w) > 2]
        head = text[:window].lower()
        return all(w in head for w in words) if words else True

    def records(self, passage, components=None):
        doc = self.system.run(passage["text"], f"synth:{passage.get('title', '')}", upto="entities", only=components)
        an = doc.layers.get("analysis")
        if an is None:
            return [], {}
        lab = an.reg.label
        sents = [" ".join(s.forms) for s in an.sents]
        recs = [(lab[a], v, lab[p], st, sents[si] if si < len(sents) else "") for a, v, p, st, si in an.records]
        about = {}
        try:
            for label, kind, sc in an.about("graph", k=8):
                about[canon(label)] = sc
        except Exception:
            pass
        return recs, about

    # ------------------------------------------------------------------ synthesis
    def synthesize(self, question, components=None, subject=None):
        u = understand(question)
        subject = (subject or u.subject or "").strip()
        subject_c = canon(subject)
        pas = self.passages(question, subject or None)
        lead_title = str(pas[0]["title"]) if pas and subject and str(pas[0]["title"]).lower() == subject.lower() else None
        clusters: dict[tuple, Statement] = {}
        numbers = defaultdict(list)                       # (subject, attribute-ish verb/object) -> [(number text, title)]
        from .facts import extract as extract_facts, merge as merge_facts
        facts = []
        for p in pas:
            title = str(p.get("title", ""))
            if subject:
                facts += extract_facts(p["text"], title, subject)
            recs, about = self.records(p, components)
            for a, v, o, st, sent in recs:
                ac, oc = canon(a), canon(o)
                if _alias_of(ac, subject_c):
                    ac = subject_c
                if _alias_of(oc, subject_c):
                    oc = subject_c
                if subject_c and subject_c not in (ac, oc) and not any(_alias_of(x, subject_c) for x in (ac, oc)):
                    # keep only statements touching the subject when the question has one
                    if not any(w in sent.lower() for w in subject_c.split() if len(w) > 3):
                        continue
                key = (ac, v.lower(), oc)
                stt = clusters.get(key)
                if stt is None:
                    stt = clusters[key] = Statement(ac, v.lower(), oc, st)
                elif stt.status != st:
                    stt.disputed = True
                for c_, raw in ((ac, a), (oc, o)):
                    d = stt.shown.setdefault(c_, {}); d[str(raw)] = d.get(str(raw), 0) + 1
                if (title, sent) not in stt.sources:
                    stt.sources.append((title, sent))
                informativeness = 0.35 if v.lower() in WEAK_VERBS else 1.0
                aboutness = 0.5 + max(about.get(ac, 0.0), about.get(oc, 0.0))
                lead_bonus = 2.0 if title == lead_title else 1.0
                stt.weight += informativeness * aboutness * lead_bonus
                for num in NUMBER.findall(sent):
                    if len(num.replace(",", "").replace(".", "")) >= 3:
                        numbers[(ac if ac == subject_c else oc, v.lower())].append((num, title))
        # "won prize" and "won Nobel Prize" are one statement: fold an object into a longer object that contains its words
        by_sv = defaultdict(list)
        for key, st_ in clusters.items():
            by_sv[(key[0], key[1])].append(key)
        for (sub, verb), keys in by_sv.items():
            keys.sort(key=lambda k: -len(k[2].split()))
            for small in list(keys):
                sw = set(small[2].split())
                for big in keys:
                    if big is small or big not in clusters or small not in clusters:
                        continue
                    if sw < set(big[2].split()):
                        tgt, src_ = clusters[big], clusters.pop(small)
                        tgt.sources += [x for x in src_.sources if x not in tgt.sources]; tgt.weight += src_.weight
                        tgt.disputed = tgt.disputed or src_.disputed or tgt.status != src_.status
                        for c_, d in src_.shown.items():
                            for raw, n in d.items():
                                tgt.shown.setdefault(c_, {})[raw] = tgt.shown.get(c_, {}).get(raw, 0) + n
                        break
        # support multiplies: a statement in three articles outweighs the same statement in one
        for s in clusters.values():
            s.weight *= 1.0 + math.log(max(1, s.support))
        ranked = sorted(clusters.values(), key=lambda s: (-s.support, -s.weight))
        agreed = [s for s in ranked if s.support >= 2]
        single = [s for s in ranked if s.support == 1]
        # numbers that disagree between articles for the same subject/verb
        ranges = []
        for key, vals in numbers.items():
            distinct = {}
            for num, title in vals:
                distinct.setdefault(num, set()).add(title)
            if len(distinct) >= 2 and key[0] == subject_c:
                ranges.append((key, sorted(((n, sorted(t)) for n, t in distinct.items()), key=lambda x: -len(x[1]))[:4]))
        focus = (u.extra or {}).get("attribute", "") or ("mechanism" if u.type == "manner" else "")
        return {"question": question, "type": u.type, "subject": subject, "focus": focus, "articles": [str(p.get("title", "")) for p in pas],
                "agreed": agreed, "single": single, "disputed": [s for s in ranked if s.disputed], "ranges": ranges,
                "facts": merge_facts([f for f in facts if f.subject.lower().strip(" ,") in (subject.lower(), subject_c) or _alias_of(canon(f.subject), subject_c)])}

    # ------------------------------------------------------------------ rendering
    @staticmethod
    def sentence(s: Statement) -> str:
        from .reader import past
        show = lambda c: max(s.shown.get(c, {c: 1}).items(), key=lambda x: x[1])[0]
        subj = show(s.subject); subj = subj[:1].upper() + subj[1:]
        verb = past(s.action) if s.status != "negated" else "did not " + s.action
        return f"{subj} {verb} {show(s.obj)}."

    def render(self, result, max_agreed=6, max_single=4):
        lines = []
        src = lambda s: "; ".join(sorted({t for t, _ in s.sources})[:3])
        if result.get("facts"):
            from .facts import render as render_facts
            txt = render_facts(result["facts"], result["subject"] or "It", focus=result.get("focus", ""))
            if txt:
                lines.append(txt)
        if result["agreed"]:
            lines.append(f"Stated by more than one article:")
            for s in result["agreed"][:max_agreed]:
                lines.append(f"  • {self.sentence(s)}  [{s.support} articles: {src(s)}]" + ("  — disputed: another article negates it" if s.disputed else ""))
        if result["single"]:
            lines.append("Stated once:")
            for s in result["single"][:max_single]:
                lines.append(f"  • {self.sentence(s)}  [{src(s)}]")
        for (subj, verb), vals in result["ranges"][:3]:
            lines.append(f"Different numbers with '{subj} {verb}': " + ", ".join(f"{n} ({', '.join(t[:2])})" for n, t in vals))
        if not lines:
            lines.append("No records about the subject in the retrieved articles.")
        lines.append(f"Read {len(result['articles'])} articles: " + ", ".join(result["articles"][:8]) + ("…" if len(result["articles"]) > 8 else ""))
        return "\n".join(lines)
