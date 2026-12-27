"""The reader's last step: which SENTENCE answers the question.

Until now the answer was the first sentence of the chosen passage, whatever the question asked. Here every sentence of
the candidate passages is scored on two things that can be explained:
  match   how much of the question's content (weighted by rarity in the index) the sentence and its title cover
  shape   does it hold what the question asks for — a person for 'who', a date for 'when', a number for 'how many',
          a place for 'where', a cause for 'why' — beyond the words already in the question
No text is generated: the winning sentence is returned as it stands in the source.
"""
import math
import re

SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“'(])")
ABBR = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|St|Jr|Sr|vs|No|U\.S|U\.K|e\.g|i\.e|c|ca|Inc|Ltd|Co|Corp|[A-Z])\.$")
MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
DATE = re.compile(rf"\b{MONTH}\b(?:\s+\d{{1,2}})?,?(?:\s+\d{{4}})?|\b\d{{1,2}}\s+{MONTH}\b|\b(?:1\d{{3}}|20\d\d)s?\b|\b\d+(?:st|nd|rd|th)[- ]century\b", re.I)
NUM = re.compile(r"\b\d[\d,.]*\b|\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|hundred|thousand|million|billion|half|dozen)\b", re.I)
NAME = re.compile(r"\b[A-Z][a-zA-Z'’-]+(?:\s+(?:[A-Z][a-zA-Z.'’-]*|of|the|de|von|van|and))*")
PLACE = re.compile(r"\b(?:in|at|near|from|on|between|along|within|off|into)\s+(?:the\s+)?(?:[a-z]+\s+)?[A-Z][a-z]+")
CAUSE = re.compile(r"\b(?:because|due to|caused by|causes?|result(?:s|ing)? (?:of|from|in)|since|so that|in order to|therefore|leads? to|reason|as a result|owing to|to (?:allow|prevent|protect|reduce|provide|make|help))\b", re.I)
AGE = re.compile(r"\b(?:million|billion|thousand)?\s*years?\s*(?:old|ago)\b|\bbillion years\b|\bborn\b|\bfounded\b", re.I)


def sentences(text):
    """Sentences, not cut after 'St.' or an initial."""
    out = []
    for s in SENT.split(re.sub(r"\s+", " ", text.strip())):
        if out and ABBR.search(out[-1]):
            out[-1] += " " + s
        elif s.strip():
            out.append(s.strip())
    return out


def wants(question):
    q = " " + re.sub(r"\s+", " ", question.lower().strip()) + " "
    if re.search(r"\bhow old\b", q): return "age"
    if re.search(r"\bhow (?:many|much|long|far|tall|high|big|large|fast|often|deep|heavy)\b|\bwhat (?:percent\w*|number|year is|age)\b|\bpopulation\b", q): return "number"
    if re.search(r"\bwhen\b|\b(?:what|which) (?:year|date|day|month|century)\b", q): return "date"
    if re.search(r"\bwho\b|\bwhose\b|\bwhom\b", q): return "person"
    if re.search(r"\bwhere\b|\b(?:what|which) (?:country|city|state|place|continent|county|town)\b", q): return "place"
    if re.search(r"\bwhy\b|\bwhat (?:is the )?(?:causes?|purpose|reason)\b", q): return "cause"
    return ""


class Idf:
    """Rarity of a word in the largest shard; unknown words count as rare."""
    def __init__(self, index):
        ix = index.shards[0][1] if hasattr(index, "shards") else index
        self.ix = getattr(ix, "bm25", ix)
        self.n = max(1, len(self.ix.titles))

    def __call__(self, term):
        i = self.ix.vocab.get(term)
        df = 0 if i is None else int(self.ix.W.indptr[i + 1] - self.ix.W.indptr[i])
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))


GENERIC = {"name", "called", "call", "known", "term", "mean", "many", "much", "long", "first", "last", "take", "come", "get", "make", "do", "did", "doe", "kind", "type", "year", "time", "located", "happen", "start", "began", "use", "used"}


def shape(want, sent, qwords):
    if not want:
        return 0.0
    if want == "age":
        return 1.0 if AGE.search(sent) and re.search(r"\d", sent) else 0.0
    if want == "date":
        return 1.0 if any(m.group(0).lower() not in qwords for m in DATE.finditer(sent)) else 0.0
    if want == "number":
        hits = [m.group(0).lower() for m in NUM.finditer(sent)]
        return 1.0 if any(h not in qwords and not re.fullmatch(r"(?:1[5-9]|20)\d\d", h) for h in hits) else (0.2 if hits else 0.0)
    if want == "person":
        for m in NAME.finditer(sent):
            ws = [w.lower().strip(".'’") for w in m.group(0).split()]
            new = [w for w in ws if w not in qwords and len(w) > 2 and w not in ("the", "and", "his", "her", "this", "that", "these", "after", "when", "while", "for", "from", "with", "its", "she", "they", "although", "however")]
            if len(new) >= 2 or (new and len(ws) >= 2):
                return 1.0
        return 0.0
    if want == "place":
        return 1.0 if any(re.findall(r"[A-Z][a-z]+", m.group(0))[-1].lower() not in qwords for m in PLACE.finditer(sent)) else 0.0
    if want == "cause":
        return 1.0 if CAUSE.search(sent) else 0.0
    return 0.0


def score_sentence(q, q_terms, idf, want, title_terms, sent, prev_terms=frozenset(), first=False):
    from ..retrieval import analyze
    st = set(analyze(sent))
    total = sum(q_terms.values()) or 1.0
    in_s = sum(w for t, w in q_terms.items() if t in st)
    in_t = sum(w for t, w in q_terms.items() if t not in st and t in title_terms)
    in_p = sum(w for t, w in q_terms.items() if t not in st and t not in title_terms and t in prev_terms)
    match = (in_s + 0.8 * in_t + 0.4 * in_p) / total
    n = len(sent.split())
    length = 0.0 if 6 <= n <= 45 else (-0.12 if n > 45 else -0.2)
    return match + 0.35 * shape(want, sent, q) + (0.04 if first else 0.0) + length


def best(question, passages, idf, top=1):
    """passages: [{title, text, prior?}] → [(score, sentence, passage)] best first."""
    from ..retrieval import analyze, clean_title
    terms = {}
    for t in analyze(question):
        terms[t] = idf(t) * (0.3 if t in GENERIC else 1.0)
    if not terms:
        return []
    qwords = {w.strip("'’.") for w in re.findall(r"[a-z0-9'’.-]+", question.lower())}
    want = wants(question)
    out, seen = [], set()
    for p in passages:
        title = clean_title(str(p.get("title", "")))
        tt = set(analyze(title))
        extra = len([t for t in tt if t not in terms]) / max(1, len(tt))       # "Blue Sky Mine" for "why is the sky blue"
        prev = frozenset()
        for i, s in enumerate(sentences(p.get("text", ""))):
            if s in seen or len(s.split()) < 4:
                prev = frozenset(analyze(s)); continue
            seen.add(s)
            sc = score_sentence(qwords, terms, idf, want, tt, s, prev, i == 0) + float(p.get("prior", 0)) - 0.10 * extra
            out.append((round(sc, 4), s, p)); prev = frozenset(analyze(s))
    out.sort(key=lambda x: -x[0])
    return out[:top]
