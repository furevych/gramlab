"""Market data for the data room: daily prices and rates, and the days on which something was announced.

Sources (all US government): Treasury yields, Federal Reserve exchange rates and decisions, EIA energy prices, BLS inflation and
jobs. An announcement is stored with the day the public learned it, not the month it is about. A source that does not answer is left
out and named in the notes; yields and Fed decisions must be there.
"""
import datetime as dt, html, json, re, time, urllib.request
from pathlib import Path

RELEASES = Path(__file__).resolve().parent / "data" / "bls_releases.json"

MON = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}
LONG = {m: i + 1 for i, m in enumerate("january february march april may june july august september october november december".split())}
SERIES = {  # id: (title, unit, how a move is measured, place in the order of a news item's path)
    "y3m": ("US 3-month yield", "%", "bp"), "y2": ("US 2-year yield", "%", "bp"), "y5": ("US 5-year yield", "%", "bp"), "y10": ("US 10-year yield", "%", "bp"), "y30": ("US 30-year yield", "%", "bp"),
    "eur": ("euro in dollars", "$", "pct"), "gbp": ("pound in dollars", "$", "pct"), "jpy": ("yen per dollar", "yen", "pct"), "cny": ("yuan per dollar", "yuan", "pct"), "dollar": ("broad dollar index", "index", "pct"),
    "wti": ("US crude oil (WTI)", "$ a barrel", "pct"), "brent": ("Brent crude oil", "$ a barrel", "pct"), "gas": ("natural gas (Henry Hub)", "$ per million Btu", "pct")}
YIELD = {"3 mo": "y3m", "2 yr": "y2", "5 yr": "y5", "10 yr": "y10", "30 yr": "y30"}
FED = "https://www.federalreserve.gov"
H10 = {"eur": "/releases/h10/hist/dat00_eu.htm", "gbp": "/releases/h10/hist/dat00_uk.htm", "jpy": "/releases/h10/hist/dat00_ja.htm", "cny": "/releases/h10/hist/dat00_ch.htm", "dollar": "/releases/h10/summary/jrxwtfb_nb.htm"}
EIA = {"wti": "https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=RWTC&f=D", "brent": "https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=RBRTE&f=D", "gas": "https://www.eia.gov/dnav/ng/hist/rngwhhdD.htm"}
TREASURY = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{y}/all?type=daily_treasury_yield_curve&field_tdr_date_value={y}&page&_format=csv"
text = lambda b: b.decode("utf-8", "replace") if isinstance(b, bytes) else b
flat = lambda s: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


# ------------------------------------------------------------------ reading each publisher's page
def treasury(csv_text):
    import csv, io
    out = []
    for r in csv.DictReader(io.StringIO(text(csv_text).lstrip("\ufeff"))):
        k = {re.sub(r"\s+", " ", (a or "").strip().lower()): v for a, v in r.items() if isinstance(v, str)}
        m = re.fullmatch(r"(\d\d?)/(\d\d?)/(\d{4})", k.get("date", "").strip())
        if m:
            day = f"{m[3]}-{int(m[1]):02d}-{int(m[2]):02d}"
            for col, sid in YIELD.items():
                try:
                    out.append((day, sid, float(k.get(col) or "")))
                except ValueError:
                    pass
    return out


def fed_rates(page, sid):
    out = []
    for d, m, y, v in re.findall(r"(\d{1,2})-([A-Za-z]{3})-(\d{2,4})\s*</t[hd]>\s*<td[^>]*>\s*(?:<[^>]+>\s*)*([\d.,]+|ND)", text(page)):
        if v != "ND" and m.lower() in MON:
            y = int(y) if len(y) == 4 else (1900 if int(y) > 60 else 2000) + int(y); out.append((f"{y}-{MON[m.lower()]:02d}-{int(d):02d}", sid, float(v.replace(",", ""))))
    return out


def eia_days(page, sid):
    """one table row is a week: 'year Mon-dd to Mon-dd', then Monday to Friday"""
    out = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", text(page), re.S | re.I):
        cells = [flat(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S | re.I)]
        m = re.match(r"(\d{4})\s+([A-Z][a-z]{2})-\s*(\d{1,2})\s+to", cells[0]) if cells else None
        if not m or len(cells) < 6:
            continue
        start = dt.date(int(m[1]), MON[m[2].lower()], int(m[3])); monday = start - dt.timedelta(start.weekday())
        for i, c in enumerate(cells[1:6]):
            if re.fullmatch(r"-?[\d,]*\.?\d+", c):
                out.append(((monday + dt.timedelta(i)).isoformat(), sid, float(c.replace(",", ""))))
    return out


def rate_changes(page):
    """{effective day: (change in basis points, upper end of the target)}"""
    out, year = {}, None
    for m in re.finditer(r"<h\d[^>]*>\s*(?:<[^>]+>\s*)*((?:19|20)\d\d)\b|<tr[^>]*>(.*?)</tr>", text(page), re.S | re.I):
        if m[1]:
            year = int(m[1]); continue
        c = [flat(x) for x in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", m[2], re.S | re.I)]
        d = re.match(r"([A-Z][a-z]+)\s+(\d{1,2})", c[0]) if len(c) >= 4 else None
        if year and d and d[1].lower() in LONG:
            n = lambda s: float((re.search(r"\d+(?:\.\d+)?", s) or ["0"])[0]); lev = re.findall(r"\d+(?:\.\d+)?", c[3])
            if lev:
                out[dt.date(year, LONG[d[1].lower()], int(d[2]))] = (n(c[1]) - n(c[2]), float(lev[-1]))
    return out


def announced(eff):
    """The Fed's table gives the day a rate takes effect: since 2015 the day after the announcement, before that the same day."""
    return eff - dt.timedelta(1) if eff.year >= 2015 else eff


def statements(page):
    days = set(re.findall(r"/newsevents/press(?:releases)?/monetary/?(\d{8})a", text(page))) | set(re.findall(r"/boarddocs/press/(?:general|monetary)/\d{4}/(\d{8})", text(page)))
    out = set()
    for d in days:
        try:
            out.add(dt.date(int(d[:4]), int(d[4:6]), int(d[6:])))
        except ValueError:
            pass
    return out


def releases(page, code):
    """{(year, month) it is about: day it was published}, from the names of the archived files"""
    out, t = {}, text(page); months = [(m.start(), int(m[2]), LONG[m[1].lower()]) for m in re.finditer(r"\b(" + "|".join(LONG) + r")\s+((?:19|20)\d\d)\b", t, re.I)]
    for m in re.finditer(code + r"_(\d{2})(\d{2})(\d{4}|\d{2})\.(?:htm|txt|pdf)", t):
        y = int(m[3]); y = y if y > 99 else (1900 if y > 60 else 2000) + y
        near = [x for x in months if x[0] < m.start()]
        try:
            day = dt.date(y, int(m[1]), int(m[2]))
        except ValueError:
            continue
        if near:
            about = (near[-1][1], near[-1][2]); lag = (day.year - about[0]) * 12 + day.month - about[1]
            if 0 <= lag <= 4:                                  # a file name next to the wrong month is not used
                out.setdefault(about, day)
    return out


def bls(ids, first, last, post):
    """monthly values as they stand today: {id: {(year, month): value}}"""
    out = {i: {} for i in ids}
    for y in range(first, last + 1, 10):
        j = json.loads(text(post("https://api.bls.gov/publicAPI/v1/timeseries/data/", {"seriesid": list(ids), "startyear": str(y), "endyear": str(min(y + 9, last))})))
        if j.get("status") != "REQUEST_SUCCEEDED":
            raise RuntimeError("BLS: " + "; ".join(j.get("message") or ["no data"])[:120])
        for s in j["Results"]["series"]:
            for r in s["data"]:
                if re.fullmatch(r"M(?:0[1-9]|1[0-2])", r["period"]):
                    try:
                        out[s["seriesID"]][(int(r["year"]), int(r["period"][1:]))] = float(r["value"])
                    except ValueError:
                        pass                                   # '-' : not published (October 2025)
    return out


# ------------------------------------------------------------------ the collector
KINDS = {"fed": ("Federal Reserve decision", "change of the target, basis points"), "cpi": ("US inflation release", "12-month change of consumer prices, %"),
         "jobs": ("US jobs release", "new jobs, thousand"), "unemployment": ("US jobs release: unemployment", "unemployment rate, %")}


def _post(url, body):
    from .datasets import UA
    with urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode(), headers={**UA, "Content-Type": "application/json"}), timeout=60) as r:
        return r.read(20_000_000)


def collect_markets(b, get=None, post=None, first=2000, pause=1.0):
    from .datasets import get as fetch
    get, post = get or fetch, post or _post; year = dt.date.today().year; prices, missing = [], []
    def part(name, f):
        b.say("reading: " + name)
        try:
            r = f()
            if not r:
                raise ValueError("the page has another form than expected")
            return r
        except Exception as e:
            m = re.search(r"\(([^()]*(?:\([^()]*\))?[^()]*)\)\s*$", str(e)); missing.append(f"{name} ({(m[1] if m else str(e))[:70]})"); return None
        finally:
            time.sleep(pause)
    for y in range(first, year + 1):
        prices += part(f"Treasury yields {y}", lambda: treasury(get(TREASURY.format(y=y), tries=3))) or []
    for sid, u in H10.items():
        prices += part(SERIES[sid][0], lambda: fed_rates(get(FED + u, tries=3), sid)) or []
    for sid, u in EIA.items():
        prices += part(SERIES[sid][0], lambda: eia_days(get(u, tries=3), sid)) or []
    prices = {(d, s): v for d, s, v in prices if d >= f"{first}-01-01"}
    b.table("series", [("series", "text"), ("title", "text"), ("unit", "text"), ("move", "text")], [(k, *v) for k, v in SERIES.items() if any(s == k for _, s in prices)], "what is measured; a move is in basis points (bp) or per cent (pct)", key=["series"])
    b.table("prices", [("day", "text"), ("series", "text"), ("value", "real")], sorted((d, s, v) for (d, s), v in prices.items()), "one value per day and series, at the close or fixing of that day", key=["day", "series"])

    ev = []
    ch = {**(part("Fed rate changes to 2002", lambda: rate_changes(get(FED + "/monetarypolicy/openmarket_archive.htm", tries=3))) or {}), **(part("Fed rate changes", lambda: rate_changes(get(FED + "/monetarypolicy/openmarket.htm", tries=3))) or {})}
    level = {announced(d): v for d, v in ch.items()}; days = set(level)
    for y in [None] + list(range(max(first, 2000), year - 5)):
        days |= part(f"Fed statements {y or 'of recent years'}", lambda: statements(get(FED + ("/monetarypolicy/fomccalendars.htm" if y is None else f"/monetarypolicy/fomchistorical{y}.htm"), tries=2))) or set()
    now = None
    for d in sorted(days):
        if d in level:
            now = level[d][1]
        if d not in level and d.weekday() not in (1, 2, 3):
            continue                                       # a statement without a rate change on a Monday or Friday is not a meeting (August 2025: the new framework)
        if d.year >= first and d <= dt.date.today():
            ev.append((d.isoformat(), "fed", d.strftime("%Y-%m"), level.get(d, (0.0, None))[0], None, now, "as announced"))
    ids = {"cpi": "CUUR0000SA0", "jobs": "CES0000000001", "unemployment": "LNS14000000"}
    vals = part("BLS values", lambda: bls(ids.values(), first - 1, year, post)) or {}
    for code, kinds in (("cpi", ["cpi"]), ("empsit", ["jobs", "unemployment"])):
        known = {tuple(map(int, k.split("-"))): dt.date.fromisoformat(d) for k, d in json.loads(RELEASES.read_text(encoding="utf-8"))[code].items()}      # days until December 2026 are in the app
        rel = {**(part(f"BLS release days after December 2026 ({code})", lambda: releases(get(f"https://www.bls.gov/bls/news-release/{code}.htm", tries=1), code)) or {}), **known}
        for k in kinds:
            v = vals.get(ids[k], {}); back = lambda ym, n: (ym[0] + (ym[1] - 1 - n) // 12, (ym[1] - 1 - n) % 12 + 1)
            f = {"cpi": lambda q: round(100 * (v[q] / v[back(q, 12)] - 1), 1), "jobs": lambda q: round(v[q] - v[back(q, 1)], 0), "unemployment": lambda q: v[q]}[k]
            for ym, day in sorted(rel.items()):
                try:
                    x = f(ym)
                except KeyError:
                    continue
                try:
                    p = f(back(ym, 1))
                except KeyError:
                    p = None
                if day.year >= first:
                    ev.append((day.isoformat(), k, f"{ym[0]}-{ym[1]:02d}", x, p, None, "as published" if k == "cpi" else "as revised later"))
    b.table("events", [("day", "text"), ("kind", "text"), ("about", "text"), ("value", "real"), ("previous", "real"), ("target", "real"), ("status", "text")], sorted(set(ev)), "what was announced and on which day; 'previous' is the value one month before", key=["day", "kind", "about"])
    b.table("kinds", [("kind", "text"), ("title", "text"), ("value_is", "text")], [(k, *v) for k, v in KINDS.items()], "", key=["kind"])

    b.between("days of the 10-year yield", b.one("select count(*) from prices where series='y10'"), 230 * (year - first), 262 * (year - first + 1))
    b.between("10-year yield on 2020-08-04, the low of that year", b.one("select value from prices where series='y10' and day='2020-08-04'") if first <= 2020 else 0.52, 0.51, 0.53)
    b.check("the yields are recent", b.one("select max(day) from prices where series='y10'") >= (dt.date.today() - dt.timedelta(12)).isoformat(), b.one("select max(day) from prices where series='y10'"))
    b.between("Fed decisions in a year", b.one("select count(*) from events where kind='fed'") / (year - first + 1), 6, 14)
    if first <= 2022:
        b.between("the Fed raised by 75 points on 2022-06-15", b.one("select value from events where kind='fed' and day='2022-06-15'"), 75, 75)
        if b.one("select count(*) from events where kind='cpi'"):
            b.between("inflation published on 2022-07-13 for June", b.one("select value from events where kind='cpi' and about='2022-06'"), 9.0, 9.1)
    b.check("yields stay in a sensible range", b.one("select count(*) from prices where series like 'y%' and (value<-1 or value>20)") == 0)
    return {"version": "up to " + b.one("select max(day) from prices"), "notes": ("Not available this time: " + "; ".join(missing) + ". " if missing else "") + "Jobs figures are today's revised ones, not what was first published. Inflation for October 2025 and October 2026 has no 12-month figure: prices were not collected in October 2025 (government shutdown). No market forecasts are included: they are sold, not free."}


RECIPES = {"markets": {"title": "Markets and announcements", "topic": "finance", "run": collect_markets, "about": "Daily US yields, exchange rates, oil and gas since 2000, and the days of Federal Reserve decisions, inflation and jobs releases.",
    "licence": "US government data, public domain (credit given)", "licence_url": "https://www.eia.gov/about/copyrights_reuse.php", "source": "US Treasury, Federal Reserve, EIA, BLS", "source_url": "https://home.treasury.gov",
    "examples": [("10-year minus 2-year yield", "select a.day, round(a.value-b.value,2) as slope from prices a join prices b on a.day=b.day and b.series='y2' where a.series='y10' order by 1"),
                 ("Fed decisions with a change", "select day, value as basis_points, target from events where kind='fed' and value<>0 order by day desc"),
                 ("Inflation releases", "select day, about, value, previous from events where kind='cpi' order by day desc")]}}
