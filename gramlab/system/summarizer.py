"""Extractive summarizer — a trained sentence-importance scorer, traceable like everything else here.

What it learns (kaggle_summarizer.ipynb): on full-text Wikipedia articles, which *body* sentences say what the human-
written lead says. Label: a body sentence is positive when its content-word recall against the lead is ≥ 0.5
(it carries lead-worthy information). Features are cheap and inspectable — no neural network:
position, length, idf mass of its terms, numbers and years, subject mention, definition/relation cues (is a, was
founded, known for, largest …), capitalised entities, pronoun start, hedges, list-likeness. Model: logistic
regression (scikit-learn), ~30 weights, saved to models/summarizer.pkl.

What it does at run time (`summarize`): given a question and passages from one or many articles, score every
sentence = learned importance + question overlap − redundancy with sentences already chosen, keep the top k in
source order, each tagged with its article, so a summary is a set of sentences you can trace, never a paraphrase.
Baselines it must beat on the held-out set (the notebook reports all three): first-k body sentences, the
`select_passages.py` heuristic, random.
"""
from __future__ import annotations

import math
import pickle
import re
from pathlib import Path

from .facts import SENT, P as FACT_PATTERNS

TOK = re.compile(r"[a-z0-9][a-z0-9'\-]*")
STOP = set("""the a an and or of in on at to for with by from as is was are were be been being it its this that these
those he she they his her their which who whom whose what when where why how not no also than then there here into
over under between after before during about such more most other some any each all both many much very can could
may might will would should has have had do does did but if while so one two first new""".split())
NUM = re.compile(r"\b\d[\d,.]*\b")
YEAR = re.compile(r"\b(?:1[5-9]|20)\d\d\b")
CUES = re.compile(r"\b(?:is a|is an|is the|was a|was an|are a|are the|known for|best known|famous for|largest|biggest|smallest|oldest|first|most|founded|established|invented|discovered|developed|created|became|served as|located in|capital of|population of|consists of|used to|used for|refers to|defined as|considered|regarded|major|main|primary|principal|leading|headquartered)\b", re.I)
HEDGE = re.compile(r"\b(?:may|might|possibly|perhaps|reportedly|allegedly|some say|it is believed|according to some)\b", re.I)
PRON = re.compile(r"^(?:he|she|it|they|this|these|those|there|his|her|its|their|such)\b", re.I)
LISTY = re.compile(r"(?:,\s*[^,]{1,25}){5,}|;\s*[^;]{1,30};")
FEATURE_NAMES = ["pos", "pos_sq", "first", "len_w", "len_w_sq", "idf_mean", "idf_sum", "n_num", "n_year", "subject", "subject_first", "cue", "n_cue",
                 "rel", "caps", "caps_ratio", "pron", "hedge", "listy", "quote", "paren", "short", "long", "question_overlap"]


def toks(s: str):
    return [t for t in TOK.findall(s.lower()) if t not in STOP and len(t) > 1]


def sentences(text: str):
    out = []
    for para in text.split("\n"):
        para = para.strip()
        if len(para.split()) < 4:
            continue
        out += [s.strip() for s in SENT.split(para) if len(s.split()) >= 4]
    return out


def features(sent: str, i: int, n: int, title: str, idf, n_docs: float, question_terms=None):
    """A fixed, inspectable feature vector for one sentence of an article."""
    ws = sent.split()
    tt = toks(sent)
    title_t = set(toks(title))
    idfs = [idf.get(t, math.log(n_docs + 1)) for t in tt] if tt else [0.0]
    caps = len(re.findall(r"\b[A-Z][a-z]+", sent[1:]))
    subj = len(title_t & set(tt)) / max(1, len(title_t)) if title_t else 0.0
    cues = len(CUES.findall(sent))
    rel = sum(1 for p in FACT_PATTERNS.values() if p.search(sent))
    qo = 0.0
    if question_terms:
        qo = len(set(question_terms) & set(tt)) / max(1, len(set(question_terms)))
    pos = i / max(1, n - 1)
    f = [pos, pos * pos, 1.0 if i == 0 else 0.0, len(ws) / 40.0, (len(ws) / 40.0) ** 2, sum(idfs) / len(idfs) / 10.0, sum(idfs) / 100.0,
         min(5, len(NUM.findall(sent))) / 5.0, min(3, len(YEAR.findall(sent))) / 3.0, subj, 1.0 if (title_t and sent.lower().startswith(tuple(title_t))) else 0.0,
         1.0 if cues else 0.0, min(4, cues) / 4.0, min(4, rel) / 4.0, min(8, caps) / 8.0, caps / max(1, len(ws)), 1.0 if PRON.match(sent) else 0.0,
         1.0 if HEDGE.search(sent) else 0.0, 1.0 if LISTY.search(sent) else 0.0, 1.0 if '"' in sent else 0.0, 1.0 if "(" in sent else 0.0,
         1.0 if len(ws) < 8 else 0.0, 1.0 if len(ws) > 45 else 0.0, qo]
    return f


def oracle_labels(sents, lead: str, k: int = 3):
    """Which k body sentences, taken together, recover most of the lead's content words — the greedy oracle used to
    train extractive summarizers. Positives are the chosen ones; the model learns to rank, not to match a ratio
    (a ratio label rewards short generic sentences, which is what run 1 found: AUC 0.80 but worse than first-3)."""
    lead_terms = set(toks(lead))
    if not lead_terms:
        return [0] * len(sents)
    sent_terms = [set(toks(s)) & lead_terms for s in sents]
    covered, chosen = set(), []
    for _ in range(min(k, len(sents))):
        best, bi = 0, None
        for i, st in enumerate(sent_terms):
            if i in chosen:
                continue
            gain = len(st - covered)
            if gain > best:
                best, bi = gain, i
        if bi is None or best == 0:
            break
        chosen.append(bi); covered |= sent_terms[bi]
    return [1 if i in chosen else 0 for i in range(len(sents))]


def label(sent: str, lead_terms: set) -> int:
    """Lead-worthy: ≥ 50% of the sentence's content words appear in the lead."""
    tt = set(toks(sent))
    if len(tt) < 3:
        return 0
    return 1 if len(tt & lead_terms) / len(tt) >= 0.5 else 0


class Scorer:
    def __init__(self, weights=None, bias=0.0, idf=None, n_docs=1.0):
        self.w, self.b, self.idf, self.n_docs = weights or [0.0] * len(FEATURE_NAMES), bias, idf or {}, n_docs

    @classmethod
    def load(cls, path):
        d = pickle.load(open(path, "rb"))
        return cls(d["weights"], d["bias"], d.get("idf", {}), d.get("n_docs", 1.0))

    def save(self, path):
        pickle.dump({"weights": self.w, "bias": self.b, "idf": self.idf, "n_docs": self.n_docs, "features": FEATURE_NAMES}, open(path, "wb"))

    def score(self, f):
        z = self.b + sum(w * x for w, x in zip(self.w, f))
        return 1.0 / (1.0 + math.exp(-max(-30, min(30, z))))

    def explain(self, f, top=5):
        parts = sorted(((w * x, name) for w, x, name in zip(self.w, f, FEATURE_NAMES)), key=lambda t: -abs(t[0]))[:top]
        return ", ".join(f"{name} {v:+.2f}" for v, name in parts)

    def summarize(self, question: str, passages, k: int = 5, question_weight: float = 1.0, redundancy: float = 0.6, min_score: float = 0.0):
        """passages: [{"title", "text", "tier"?}] (all passages of one article, or several articles). Returns
        [{"sentence", "title", "score", "why"}] in source order — a traceable extract."""
        qt = toks(question)
        cands = []
        for pi, p in enumerate(passages):
            title = str(p.get("title", ""))
            sents = sentences(p.get("text", ""))
            for i, s in enumerate(sents):
                f = features(s, i, len(sents), title, self.idf, self.n_docs, qt)
                imp = self.score(f)
                qo = f[-1]
                sc = imp + question_weight * qo - (0.15 if PRON.match(s) else 0.0)
                tier = p.get("tier", 2)
                sc += 0.05 * (3 - min(3, tier))
                cands.append({"sentence": s, "title": title, "score": round(sc, 3), "importance": round(imp, 3), "overlap": round(qo, 2), "order": (pi, i), "toks": set(toks(s)), "why": self.explain(f, 3)})
        cands.sort(key=lambda c: -c["score"])
        chosen = []
        for c in cands:
            if c["score"] < min_score:
                break
            if any(len(c["toks"] & d["toks"]) / max(1, len(c["toks"] | d["toks"])) > redundancy for d in chosen):
                continue
            chosen.append(c)
            if len(chosen) >= k:
                break
        chosen.sort(key=lambda c: c["order"])
        for c in chosen:
            c.pop("toks", None); c.pop("order", None)
        return chosen


def render(items, max_chars: int = 1200):
    out, n = [], 0
    for it in items:
        line = f"{it['sentence']}  [{it['title']}]"
        if n + len(line) > max_chars and out:
            break
        out.append(line); n += len(line)
    return "\n".join(out)


def default_scorer(models_dir=None):
    """The trained scorer when models/summarizer.pkl exists, else a hand-set prior (position + cues + idf) so the
    feature is usable before the Kaggle run finishes."""
    for d in ([Path(models_dir)] if models_dir else []) + [Path(__file__).resolve().parents[2] / "models"]:
        p = Path(d) / "summarizer.pkl"
        if p.exists():
            try:
                return Scorer.load(p)
            except Exception:
                pass
    w = dict.fromkeys(FEATURE_NAMES, 0.0)
    w.update({"pos": -1.2, "first": 0.8, "idf_mean": 0.6, "n_num": 0.5, "n_year": 0.3, "subject": 0.9, "subject_first": 0.4, "cue": 0.6, "n_cue": 0.3,
              "rel": 0.6, "caps_ratio": -0.4, "pron": -0.8, "hedge": -0.4, "listy": -0.6, "short": -0.7, "long": -0.5, "len_w": 0.2})
    return Scorer([w[n] for n in FEATURE_NAMES], -0.8)
