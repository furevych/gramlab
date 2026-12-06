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


def collect_query(chat, subject: str, metric: str, k: int = 60, years: int = 0):
    """Dated numbers about <subject> <metric> from ANY passage in the index (not only the subject's own article):
    retrieve, keep sentences that name the subject (or come from an article titled with it), mention the metric and
    carry a year and a number. For 'new york rent over the last 5 years' the sentences live in Rent regulation in
    New York, Housing in NYC, the collected pages — not in the New York City lead."""
    from ..retrieval import clean_title
    index = chat.index
    sw = [w for w in re.findall(r"[a-z0-9-]+", subject.lower()) if len(w) > 2]
    mw = [w for w in re.findall(r"[a-z0-9-]+", metric.lower()) if len(w) > 2]
    rows, seen = [], set()
    for p in chat.retrieve(f"{subject} {metric}", k) or []:
        t = str(p.get("title", ""))
        tl = clean_title(t).lower()
        title_has = all(w in tl for w in sw)
        tier = index.tier_of_title(t) if hasattr(index, "tier_of_title") else 2
        per_sentence = {}
        for r in rows_from_text(p.get("text", ""), subject, t, tier):
            sl = r["sentence"].lower()
            if not (title_has or all(w in sl for w in sw)):
                continue
            if mw and not any(w in sl or w in r["metric"] for w in mw):
                continue
            # one value per sentence: the number nearest the metric word (a sale sentence also carries square feet)
            pos = min([sl.find(w) for w in mw if sl.find(w) >= 0] or [0])
            dist = abs(sl.find(str(r["text"]).lower()[:6]) - pos) if r.get("text") else 0
            k = r["sentence"][:80]
            if k not in per_sentence or dist < per_sentence[k][0]:
                per_sentence[k] = (dist, r)
        for _, r in per_sentence.values():
            key = (r["metric"], r["sort"], round(r["value"], 6), r["sentence"][:60])
            if key in seen:
                continue
            seen.add(key); rows.append(r)
    for r in rows:
        r["year"] = int(r["sort"][:4]) if r.get("sort") else 0
        r["label"] = r.get("date") or r.get("sort")
    if years:
        ys = [r["year"] for r in rows if r["year"]]
        if ys:
            latest = max(ys)
            rows = [r for r in rows if r["year"] and r["year"] >= latest - years]
    rows.sort(key=lambda r: (r["metric"], r["sort"]))
    return rows


def fmt(v, unit=""):
    """238000000 US$ → 'US$238 million'; 33000 units → '33,000 units'; 3.4 % → '3.4%'."""
    cur = unit if unit in ("US$", "$", "€", "£", "USD", "EUR", "GBP") else ""
    tail = "" if cur else (unit if unit in ("%",) else (" " + unit if unit else ""))
    a = abs(v)
    if a >= 1e12:
        num = f"{v / 1e12:.3g} trillion"
    elif a >= 1e9:
        num = f"{v / 1e9:.3g} billion"
    elif a >= 1e6:
        num = f"{v / 1e6:.3g} million"
    elif float(v).is_integer():
        num = f"{int(v):,}"
    else:
        num = f"{v:,.2f}".rstrip("0").rstrip(".")
    return f"{cur}{num}{tail}" if cur in ("US$", "$", "€", "£") else (f"{num} {cur}".strip() if cur else f"{num}{tail}")


def trend_text(rows, subject, metric, years=0):
    """Direction and points per metric, in words a reader can check."""
    if not rows:
        return ""
    out = []
    by = {}
    for r in rows:
        by.setdefault(r["metric"], []).append(r)
    for m, rs in sorted(by.items(), key=lambda kv: -len(kv[1]))[:4]:
        rs = sorted(rs, key=lambda r: r["sort"])
        first, last = rs[0], rs[-1]
        line = f"{m}: {len(rs)} dated value(s)"
        if len(rs) >= 2 and first["value"] and first["sort"] != last["sort"]:
            ch = (last["value"] - first["value"]) / abs(first["value"]) * 100
            word = "up" if ch > 0.5 else ("down" if ch < -0.5 else "flat")
            line += f" — {word} {abs(ch):.0f}% from {fmt(first['value'], first.get('unit',''))} ({first.get('label') or first['sort']}) to {fmt(last['value'], last.get('unit',''))} ({last.get('label') or last['sort']})"
        out.append(line)
        for r in rs[-6:]:
            out.append(f"  • {r.get('label') or r['sort']}: {fmt(r['value'], r.get('unit',''))} — {r['sentence'][:140]} [{r['source']}, tier {r['tier']}]")
    return "\n".join(out)
