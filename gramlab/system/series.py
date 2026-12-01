"""Numbers over time, from sentences — the data behind charts and dashboards.

A module record such as "US CPI inflation was 3.4% in December 2023 (BLS)." or "Nvidia reported revenue of US$60.9
billion in fiscal 2024." is one observation. `collect(chat, subjects, metric)` reads every passage of each subject's
article(s) across all mounted shards (Wikipedia, modules, personal, chat), takes each sentence that has a number with a
unit or scale AND a date (year, month + year, quarter, fiscal year), names the metric from the nearest attribute word
(or the subject itself when the subject *is* the series), and returns rows:

    {"subject", "metric", "value", "unit", "text", "date", "sort", "source", "tier", "sentence"}

Nothing is interpolated or computed; `sort` is a YYYY-MM key for ordering. The app's Charts tab draws these rows, and
a Dashboard artifact can be fed the same JSON.
"""
from __future__ import annotations

import re

from .facts import ATTR_WORDS, SENT
from ..retrieval import clean_title

MONTHS = {m: i + 1 for i, m in enumerate("january february march april may june july august september october november december".split())}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})
DATE = re.compile(r"\b(?:(?:in|for|at|during|as of|ending|ended)\s+)?(?:(?:(?P<q>q[1-4]|first quarter|second quarter|third quarter|fourth quarter)\s+(?:of\s+)?)|(?P<fy>fiscal(?: year)?\s+)|(?P<mon>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+)?(?P<y>(?:19|20)\d\d)\b", re.I)
NUM = re.compile(r"(?P<cur>US\$|\$|€|£|¥)?\s?(?P<n>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?P<scale>trillion|billion|million|thousand|bn|mn|k)?\s*(?P<unit>%|percent|percentage points?|basis points|bps|(?:current\s+)?(?:US\s+|U\.S\.\s+)?dollars(?:\s+per\s+person)?|mg|g|kg|ml|L\b|hours?|days?|weeks?|years?|employees|people|persons|units|shares|vehicles|barrels|tons?|tonnes|units|million units|dollars|euros|usd|eur|gbp|points|index points)?", re.I)
STRIP_WORDS = set("reported reports had has have was were is are of its it's the a an with at in on for to by about and total bank world world-bank announced said recorded net".split())
SCALE = {"trillion": 1e12, "billion": 1e9, "bn": 1e9, "million": 1e6, "mn": 1e6, "thousand": 1e3, "k": 1e3}
Q_MONTH = {"q1": 3, "first quarter": 3, "q2": 6, "second quarter": 6, "q3": 9, "third quarter": 9, "q4": 12, "fourth quarter": 12}
SERIES_WORDS = re.compile(r"\b(life expectancy|expectancy|research and development expense|research and development|operating expenses?|expenses?|cost of revenue|operating income|capital expenditures?|repurchases?|buybacks?|interest expense|income tax|rate|inflation|index|yield|price|unemployment|gdp per capita|gdp|cpi|pce|spread|debt|deficit|m2|balance sheet|population|revenue|sales|income|profit|cash flow|margin|employees|shares|capex|r&d|dividends?|eps|market cap(?:italization)?|valuation|growth|starts|sentiment|exports?|imports?|births?|deaths?|area|literacy|enrollment|emissions)\b", re.I)


def _date(sent: str, after: int):
    """Nearest date expression after the number (then anywhere in the sentence)."""
    best = None
    for m in list(DATE.finditer(sent[after:])) + list(DATE.finditer(sent)):
        y = int(m.group("y"))
        mo = None
        if m.group("mon"):
            mo = MONTHS.get(m.group("mon").lower()[:3])
        elif m.group("q"):
            mo = Q_MONTH.get(m.group("q").lower())
        label = m.group(0).strip()
        label = re.sub(r"^(?:in|for|at|during|as of|ending|ended)\s+", "", label, flags=re.I)
        best = (label, f"{y:04d}-{mo:02d}" if mo else f"{y:04d}-00", bool(m.group("fy")))
        break
    return best


def _metric(sent: str, start: int, end: int, subject: str):
    before = sent[max(0, start - 90):start]
    after = sent[end:end + 50]
    # "27.71 percent of revenue", "13% of total revenue": a share, not the metric itself
    ms = re.match(r"\s*(?:percent\s+|%\s*)?of\s+(?:total\s+|its\s+|the\s+|consolidated\s+)?(?:fiscal\s+\d{4}\s+|\d{4}\s+)?([a-z][a-z ]{2,30}?)\b(?:\s+(?:for|in|during|came|was|were)\b|[,.]|$)", after, re.I)
    # "revenue for the Taiwan geographic area equal to 15.77 percent of consolidated revenue": a geographic/segment share
    mg = re.search(r"for the ([A-Za-z][\w .&-]{1,40}?) (?:geographic area|segment|region|business)\b", before, re.I)
    if mg and ms:
        return f"share of {ms.group(1).strip().lower()}: {mg.group(1).strip()}"
    ratio_before = re.search(r"\b(margin|share|rate|growth|ratio|yield|return)\b", before[-40:], re.I)
    if ms and not ratio_before and re.search(r"%|percent", sent[start:end + 12], re.I):
        return "share of " + ms.group(1).strip().lower()
    m = ATTR_WORDS.search(before) or SERIES_WORDS.search(before) or ATTR_WORDS.search(after) or SERIES_WORDS.search(after)
    if m:
        w = m.group(1).lower()
        # "net income", "operating cash flow", "market capitalization": take the phrase ending at the word
        ctx = re.sub(r"[^a-z0-9&%\s-]", " ", (before + " " + after).lower())     # drop possessives / punctuation
        phrase = re.search(r"((?:[a-z0-9&-]+\s){0,2}" + re.escape(w) + r")\b", ctx)
        name = (phrase.group(1) if phrase else w).strip()
        subj_words = set(subject.lower().split())
        words = [x for x in name.split() if x not in STRIP_WORDS and x not in subj_words and x != "s" and not re.fullmatch(r"(?:19|20)\d\d|fiscal|fy\d*|q[1-4]", x)]
        return " ".join(words) if words else w
    return subject.lower()


def rows_from_text(text: str, subject: str, source: str, tier: int = 2):
    out = []
    for sent in SENT.split(text):
        s = sent.strip()
        if not s or not re.search(r"\d", s):
            continue
        for m in NUM.finditer(s):
            if not (m.group("scale") or m.group("unit") or m.group("cur")):
                # a bare number counts only when comma-grouped and next to an attribute word ("population was 36,991,981 in 2021")
                if not ("," in m.group("n") and (ATTR_WORDS.search(s[max(0, m.start() - 60):m.start()]) or SERIES_WORDS.search(s[max(0, m.start() - 60):m.start()]))):
                    continue
            if DATE.fullmatch(m.group("n")) or re.fullmatch(r"(?:19|20)\d\d", m.group("n")):
                continue
            d = _date(s, m.end())
            if not d:
                continue
            n = float(m.group("n").replace(",", ""))
            scale = (m.group("scale") or "").lower()
            value = n * SCALE.get(scale, 1)
            unit = (m.group("unit") or "").strip()
            cur = (m.group("cur") or "").strip()
            unit = (cur + (" " if unit else "") + unit).strip() or ("" if not scale else "")
            if cur and not m.group("unit"):
                unit = cur
            if unit.lower() in ("percent",):
                unit = "%"
            out.append({"subject": subject, "metric": _metric(s, m.start(), m.end(), subject), "value": value,
                        "unit": unit, "text": m.group(0).strip(), "date": d[0], "sort": d[1], "fiscal": d[2],
                        "source": source, "tier": tier, "sentence": s})
    return out


def collect(chat, subjects, metric: str = "", max_passages: int = 400):
    """Rows for each subject from every passage of its article(s) in every mounted shard."""
    from .synth import Synthesizer
    index = chat.index
    titles = getattr(index, "titles", None)
    rows = []
    for subject in [s.strip() for s in subjects if s.strip()]:
        synth = Synthesizer(index, getattr(chat, "system", None), title_map=getattr(chat, "_title", None), k_articles=8, per_article_words=100000)
        hit = chat.route(subject)[1] if hasattr(chat, "route") else None
        name = clean_title(str(hit["title"])) if hit else subject
        seen = set()
        for p in synth.passages(subject, subject=name)[:max_passages]:
            t = str(p.get("title", ""))
            if clean_title(t).lower() != name.lower() and clean_title(t).lower() != subject.lower():
                continue
            key = (t, p.get("index"))
            if key in seen:
                continue
            seen.add(key)
            tier = index.tier_of_title(t) if hasattr(index, "tier_of_title") else 2
            rows += rows_from_text(p["text"], name, t, tier)
    if metric:
        mw = metric.lower().strip()
        rows = [r for r in rows if mw in r["metric"] or mw in r["sentence"].lower()[:200] and r["metric"] == r["subject"].lower()]
    # dedupe identical observations (same subject, metric, sort, value) keeping the best tier
    best = {}
    for r in rows:
        k = (r["subject"], r["metric"], r["sort"], round(r["value"], 6))
        if k not in best or r["tier"] < best[k]["tier"]:
            best[k] = r
    rows = sorted(best.values(), key=lambda r: (r["subject"], r["metric"], r["sort"]))
    return rows


def table(rows):
    """Compact text rendering (CLI / chat)."""
    if not rows:
        return "no dated numbers found"
    lines = []
    cur = None
    for r in rows:
        head = f"{r['subject']} — {r['metric']}"
        if head != cur:
            cur = head; lines.append(head + ":")
        lines.append(f"  {r['date']:>16}  {r['text']:>24}   [{r['source']}, tier {r['tier']}]")
    return "\n".join(lines)


def profile(chat, subject: str, peers=None, max_metrics: int = 12):
    """An indicator sheet in the manner of a regional-economy chart pack: a one-paragraph overview from the subject's
    article, a table of latest values (subject vs peers, same metrics), small trend charts per metric, and the sources
    with their tiers. All from stored sentences; nothing estimated."""
    from ..retrieval import clean_title
    peers = [p.strip() for p in (peers or []) if p.strip()]
    names = [subject] + peers
    rows = collect(chat, names)
    out = {"subject": subject, "peers": peers, "overview": "", "latest": [], "trends": [], "table": [], "sources": []}
    hit = None
    try:
        hit = chat.route(subject)[1]
    except Exception:
        pass
    if hit:
        from .facts import first_sentence
        from ..retrieval import section_base
        out["overview"] = first_sentence(hit["text"])
        out["title"] = section_base(str(hit.get("title", "")))
    by = {}
    for r in rows:
        by.setdefault((r["subject"], r["metric"], r["unit"]), []).append(r)
    subj_keys = [k for k in by if k[0].lower() == (out.get("title") and clean_title(out["title"]).lower() or subject.lower()) or k[0].lower() == subject.lower()]
    # metrics ordered by number of points, then latest date
    subj_keys.sort(key=lambda k: (-len(by[k]), "".join(chr(255 - ord(c)) for c in max(r["sort"] for r in by[k]))))
    for k in subj_keys[:max_metrics]:
        pts = sorted(by[k], key=lambda r: r["sort"])
        last, prev = pts[-1], (pts[-2] if len(pts) > 1 else None)
        change = None
        if prev and prev["value"]:
            change = (last["value"] / prev["value"] - 1) * 100
        out["latest"].append({"metric": k[1], "unit": k[2], "value": last["value"], "text": last["text"], "date": last["date"], "source": last["source"], "tier": last["tier"],
                              "prev_text": prev["text"] if prev else "", "prev_date": prev["date"] if prev else "", "change_pct": round(change, 1) if change is not None else None, "points": len(pts)})
        if len(pts) >= 2:
            out["trends"].append({"metric": k[1], "unit": k[2], "points": [{"date": r["date"], "sort": r["sort"], "value": r["value"], "text": r["text"], "source": r["source"], "tier": r["tier"]} for r in pts]})
    # comparison table: latest value of each of the subject's metrics for every name that has it
    for k in subj_keys[:max_metrics]:
        row = {"metric": k[1], "unit": k[2], "values": {}}
        for name in names:
            cands = [kk for kk in by if kk[1] == k[1] and (kk[0].lower() == name.lower() or (name == subject and kk in subj_keys))]
            if cands:
                pts = sorted(by[cands[0]], key=lambda r: r["sort"])
                row["values"][name] = {"text": pts[-1]["text"], "date": pts[-1]["date"]}
        if len(row["values"]) > 1 or not peers:
            out["table"].append(row)
    seen = {}
    for r in rows:
        if r["subject"].lower() in {n.lower() for n in names}:
            seen.setdefault(r["source"], r["tier"])
    out["sources"] = [{"source": s, "tier": t} for s, t in seen.items()]
    out["n_rows"] = len(rows)
    return out
