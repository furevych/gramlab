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


# ---------------------------------------------------------------------------------------------------------------
# Free text (an essay, a memo, a post) — not an encyclopedia article. The trained scorer learned "what a Wikipedia
# lead keeps": first sentence, definitions, numbers. An argumentative text is built the other way round: a vague
# opener, evidence in the middle, the claim at the end. So here the extract is organised by ROLE, each role with its
# own inspectable score, and the scorer's importance is only one term:
#   claim   — the sentence most connected to all others (TextRank centrality) that carries a claim cue
#             ("I realized", "this makes", "isn't just … it's about", "therefore"), with a conclusion-paragraph bonus
#   support — specific sentences (numbers, named things, rare words) that share vocabulary with the claim
#   vague   — openers made of abstract words ("a very particular asset", "until now") are penalised, not rewarded
CLAIM = re.compile(r"\b(?:i realized|i realised|i learned|i found|i believe|i think|the point is|this means|this makes|that makes|which makes|so,|therefore|thus|hence|in short|in other words|it(?:'s| is)n'?t (?:just|only) about|it'?s about|isn'?t just|is not just|what matters|the lesson|the takeaway|the key|the real|turns out|because of this|as a result|that is why|this is why|the benefit|the advantage|the problem|the issue)\b", re.I)
VAGUE = re.compile(r"\b(?:very particular|particular|certain|something|thing|things|stuff|recently|until now|even to me|in general|a lot|kind of|sort of|interesting|various|quite)\b", re.I)
STOP2 = set("""i me my myself we our us you your he she it its they them their this that these those there here what which who whom
when where why how all any both each few more most other some such no nor not only own same so than too very can will just
also even still yet ever never often always now then once about above after again against because before below between
during into through under until while would could should might must may shall do does did done doing have has had having
be been being am is are was were get got make makes made know knew known think thought say said see saw way ways thing things
one two many much lot people person time year years day days new old good well back come came go went take took give gave
use used using offers offer process""".split())
FIRST_PERSON = re.compile(r"\b(?:i|i'm|i've|i'd|me|my|myself|we|our|us)\b", re.I)


def _vec(tt, idf, n_docs):
    v = {}
    for t in tt:
        v[t] = v.get(t, 0.0) + idf.get(t, math.log(n_docs + 1))
    return v


def _cos(a, b):
    if not a or not b:
        return 0.0
    num = sum(w * b.get(t, 0.0) for t, w in a.items())
    da = math.sqrt(sum(w * w for w in a.values())); db = math.sqrt(sum(w * w for w in b.values()))
    return num / (da * db) if da and db else 0.0


def centrality(vecs, iters: int = 20, d: float = 0.85):
    n = len(vecs)
    if n == 0:
        return []
    sim = [[_cos(vecs[i], vecs[j]) if i != j else 0.0 for j in range(n)] for i in range(n)]
    rows = [sum(r) or 1.0 for r in sim]
    r = [1.0 / n] * n
    for _ in range(iters):
        r = [(1 - d) / n + d * sum(sim[j][i] / rows[j] * r[j] for j in range(n)) for i in range(n)]
    m = max(r) or 1.0
    return [x / m for x in r]


def summarize_text(text: str, scorer: "Scorer", k: int = 3, title: str = ""):
    """Role-based extract of one free text. Returns {"genre", "claim", "support", "items", "keywords", "abstract", "why"}."""
    paras = [p.strip() for p in text.split("\n") if len(p.strip().split()) >= 4]
    sents, para_of = [], []
    for pi, para in enumerate(paras):
        for s in SENT.split(para):
            s = s.strip()
            if len(s.split()) >= 4:
                sents.append(s); para_of.append(pi)
    n = len(sents)
    if n == 0:
        return {"genre": "empty", "items": [], "keywords": [], "abstract": "", "why": "no sentence of 4+ words"}
    toks_all = [[t for t in toks(s) if t not in STOP2] for s in sents]
    # idf: the trained table when present, blended with a within-text idf so that words repeated across the text's own
    # sentences (its topic) weigh more than words that occur once; with no table the within-text idf stands alone
    df = {}
    for tt in toks_all:
        for t in set(tt):
            df[t] = df.get(t, 0) + 1
    local = {t: math.log((n + 1) / (c + 0.5)) for t, c in df.items()}
    nd = scorer.n_docs if scorer.idf else 1.0
    g = scorer.idf or {}
    idf = {t: (0.5 * g.get(t, math.log(nd + 1)) / 10.0 + 0.5 * (1.0 + 1.0 / (1.0 + local[t]))) if g else (1.0 + 1.0 / (1.0 + local[t])) for t in df}
    vecs = [_vec(tt, idf, nd) for tt in toks_all]
    cent = centrality(vecs)
    fp = sum(1 for s in sents if FIRST_PERSON.search(s)) / n
    genre = "essay" if fp >= 0.25 or any(CLAIM.search(s) for s in sents[-3:]) else "expository"
    last_para = max(para_of) if para_of else 0
    rows = []
    for i, s in enumerate(sents):
        f = features(s, i, n, title, idf, nd)
        imp = scorer.score(f)
        tt = toks_all[i]
        idfs = [idf.get(t, math.log(nd + 1)) for t in tt] or [0.0]
        spec = min(1.0, (min(3, len(NUM.findall(s))) * 0.25 + min(4, len(re.findall(r"\b[A-Z][a-z]+", s[1:]))) * 0.1 + (sum(idfs) / len(idfs)) / 12.0))
        vague = min(1.0, len(VAGUE.findall(s)) * 0.35) * (1.0 if spec < 0.4 else 0.3)
        claim_cue = 1.0 if CLAIM.search(s) else 0.0
        concl = 1.0 if (para_of[i] == last_para and last_para > 0) else 0.0
        opener = 1.0 if i == 0 else 0.0
        if genre == "essay":
            claim = 1.2 * cent[i] + 1.0 * claim_cue + 0.5 * concl - 1.0 * vague - 0.3 * opener * (1 - spec) + 0.2 * imp
            support = 1.0 * cent[i] + 1.2 * spec - 0.8 * vague - 0.5 * claim_cue + 0.3 * imp
        else:
            claim = 1.0 * cent[i] + 0.8 * imp + 0.4 * claim_cue - 0.8 * vague
            support = 0.8 * cent[i] + 1.0 * spec + 0.5 * imp - 0.8 * vague
        rows.append({"i": i, "sentence": s, "para": para_of[i], "centrality": round(cent[i], 2), "specificity": round(spec, 2), "vague": round(vague, 2),
                     "claim_cue": int(claim_cue), "conclusion": int(concl), "importance": round(imp, 2), "claim_score": round(claim, 3), "support_score": round(support, 3)})
    c = max(rows, key=lambda r: r["claim_score"])
    cv = vecs[c["i"]]
    chosen = [dict(c, role="claim")]
    # a claim that opens with a pronoun ("It isn't just about…") leans on the sentence before it: attach that one
    if c["i"] > 0 and PRON.match(c["sentence"]) and (CLAIM.search(sents[c["i"] - 1]) or para_of[c["i"] - 1] == c["para"]):
        prev = rows[c["i"] - 1]
        chosen.insert(0, dict(prev, role="claim"))
        for t, w in vecs[prev["i"]].items():
            cv[t] = cv.get(t, 0.0) + w
    for r in sorted(rows, key=lambda r: -(r["support_score"] + 0.6 * _cos(vecs[r["i"]], cv))):
        if r["i"] == c["i"]:
            continue
        if any(_cos(vecs[r["i"]], vecs[d["i"]]) > 0.6 for d in chosen):
            continue
        chosen.append(dict(r, role="support"))
        if len(chosen) >= k:
            break
    chosen.sort(key=lambda r: r["i"])
    freq = {}
    for tt in toks_all:
        for t in set(tt):
            freq[t] = freq.get(t, 0) + 1
    named = set(t.lower() for t in re.findall(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]+", text, re.M))
    kw = sorted((t for t in freq if not VAGUE.fullmatch(t) and not (NUM.fullmatch(t) and not YEAR.fullmatch(t))), key=lambda t: -(freq[t] * idf.get(t, 1.0) * (2.0 if t in named or NUM.fullmatch(t) else 1.0)))[:8]
    for r in chosen:
        parts = [f"centrality {r['centrality']}", f"specific {r['specificity']}"]
        if r["claim_cue"]:
            parts.append("claim cue")
        if r["conclusion"]:
            parts.append("conclusion ¶")
        if r["vague"]:
            parts.append(f"vague −{r['vague']}")
        r["why"] = ", ".join(parts)
    abstract = " ".join(r["sentence"] for r in chosen)
    return {"genre": genre, "first_person": round(fp, 2), "sentences": n, "claim": c["sentence"], "support": [r["sentence"] for r in chosen if r["role"] == "support"],
            "items": chosen, "keywords": kw, "abstract": abstract, "all": rows,
            "why": f"{genre}: claim = most central sentence with a claim cue ({'last' if c['conclusion'] else 'body'} paragraph); support = specific sentences sharing its vocabulary"}
