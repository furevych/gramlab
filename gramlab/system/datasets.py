"""The data room: structured datasets for analytics, kept apart from the articles the chat reads.

Each dataset is a folder <data>/datasets/<name>/ with <name>.sqlite and dataset.json (what it is, licence, source,
tables, checks, example queries). A collector downloads from the publisher's own address, builds a NEW file beside the
old one, runs its checks (row counts, empty keys, duplicates, broken links, ranges, known sums, shrinkage against the
previous version) and only then swaps it in. One failed check and the old data stays.

Queries are read-only: the file is opened read-only, only SELECT is authorised, with a time and a row limit.
"""
import csv, io, json, re, sqlite3, threading, time, urllib.parse, urllib.request, zipfile
from pathlib import Path

UA = {"User-Agent": "gramlab/0.1 (personal research tool)", "Accept": "*/*"}
JOBS = {}                                        # name -> {"state", "message", "started"}
_lock = threading.Lock()


class CheckFailed(Exception):
    pass


def root(d):
    p = Path(d) / "datasets"; p.mkdir(parents=True, exist_ok=True)
    return p


def _name(n):
    n = str(n or "")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,60}", n):
        raise ValueError("unknown dataset")
    return n


def get(url, tries=4, limit=400_000_000, timeout=120, whole=1800):
    """timeout: seconds of silence; whole: seconds for the whole file, so a very slow answer cannot hold the collection for ever"""
    err = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                b, end = bytearray(), time.time() + whole
                while len(b) <= limit and (part := r.read1(1 << 20)):
                    b += part
                    if time.time() > end:
                        raise TimeoutError(f"not finished after {whole // 60} minutes")
                b = bytes(b)
                if r.length:                      # closed before the end
                    raise ConnectionError("the answer was cut off")
            if len(b) > limit:
                raise CheckFailed(f"{url} is larger than expected")
            return b
        except CheckFailed:
            raise
        except Exception as e:
            err = e
            if getattr(e, "code", None) in (400, 401, 403, 404):
                break                             # refused or gone: do not insist
            if getattr(e, "code", None) == 429:            # the publisher asks for a pause: respect it
                wait = str((e.headers or {}).get("Retry-After") or ""); time.sleep(min(900, max(65, int(wait) if wait.isdigit() else 0)))
            time.sleep(3 * (k + 1))
    raise RuntimeError(f"download failed: {url[:110]} ({err})")


def num(x):
    try:
        return float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return None


class Build:
    def __init__(self, path, say):
        self.path, self.say, self.checks, self.about = path, say, [], {}
        self.c = sqlite3.connect(path)

    def table(self, name, cols, rows, about="", key=None):
        """cols: [(name, type)]; key: columns that must be unique and never empty."""
        self.c.execute(f'create table "{name}" ({", ".join(f"{chr(34)}{a}{chr(34)} {t}" for a, t in cols)})')
        self.c.executemany(f'insert into "{name}" values ({",".join("?" * len(cols))})', rows)
        self.about[name] = about
        if key:
            k = ", ".join(f'"{x}"' for x in key)
            empty = self.one(f'select count(*) from "{name}" where ' + " or ".join(f'"{x}" is null or "{x}"=\'\'' for x in key))
            dup = self.one(f'select count(*) from (select 1 from "{name}" group by {k} having count(*)>1)')
            self.check(f"{name}: every row has its own {' + '.join(key)}", empty == 0 and dup == 0, f"{empty} empty, {dup} repeated")

    def one(self, sql, *a):
        return self.c.execute(sql, a).fetchone()[0]

    def check(self, what, ok, detail=""):
        self.checks.append({"check": what, "ok": bool(ok), "detail": str(detail)})
        if not ok:
            raise CheckFailed(f"{what} ({detail})")

    def between(self, what, value, lo, hi):
        self.check(what, value is not None and lo <= value <= hi, f"{value} (expected {lo:g} to {hi:g})")

    def links(self, table, col, other, ocol):
        n = self.one(f'select count(*) from "{table}" t left join "{other}" o on t."{col}"=o."{ocol}" where t."{col}" is not null and o."{ocol}" is null')
        self.check(f"{table}.{col} always exists in {other}", n == 0, f"{n} broken links")


# --------------------------------------------------------------------------------------------- the collectors
WB = {"NY.GDP.MKTP.CD": "GDP (US$)", "NY.GDP.PCAP.CD": "GDP per person (US$)", "NY.GDP.PCAP.PP.CD": "GDP per person, PPP (int. $)", "NY.GDP.MKTP.KD.ZG": "GDP growth (%)",
      "FP.CPI.TOTL.ZG": "Inflation (%)", "SL.UEM.TOTL.ZS": "Unemployment (%)", "NE.EXP.GNFS.ZS": "Exports (% of GDP)", "NE.IMP.GNFS.ZS": "Imports (% of GDP)",
      "GC.DOD.TOTL.GD.ZS": "Central government debt (% of GDP)", "FR.INR.LEND": "Lending interest rate (%)", "PA.NUS.FCRF": "Exchange rate (local currency per US$)",
      "BX.KLT.DINV.WD.GD.ZS": "Foreign direct investment, inflow (% of GDP)", "SI.POV.GINI": "Inequality (Gini index)", "GB.XPD.RSDV.GD.ZS": "Research spending (% of GDP)",
      "SP.POP.TOTL": "Population", "SP.POP.GROW": "Population growth (%)", "SP.URB.TOTL.IN.ZS": "Urban population (%)", "SP.POP.65UP.TO.ZS": "Population aged 65+ (%)",
      "SP.DYN.LE00.IN": "Life expectancy (years)", "SP.DYN.IMRT.IN": "Infant deaths (per 1,000 births)", "SP.DYN.TFRT.IN": "Births per woman",
      "SH.XPD.CHEX.GD.ZS": "Health spending (% of GDP)", "SH.XPD.CHEX.PC.CD": "Health spending per person (US$)", "SH.MED.PHYS.ZS": "Doctors (per 1,000 people)",
      "SE.XPD.TOTL.GD.ZS": "Education spending (% of GDP)", "SE.ADT.LITR.ZS": "Adult literacy (%)", "IT.NET.USER.ZS": "Internet users (%)", "IT.CEL.SETS.P2": "Mobile subscriptions (per 100 people)"}


def stated_licence(ind):
    """The licence the World Bank states for one indicator ('' when it states none)."""
    try:
        j = json.loads(get(f"https://api.worldbank.org/v2/sources/2/series/{ind}/metadata?format=json", tries=3))
    except (RuntimeError, ValueError):
        return ""
    stack, found = [j], {}
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            i = str(x.get("id", "")).lower().replace("_", "")
            if "license" in i and isinstance(x.get("value"), str):
                found[i] = x["value"].strip()
            stack += x.values()
        elif isinstance(x, list):
            stack += x
    return found.get("licensetype") or next(iter(found.values()), "")


def world_economy(b):
    api = "https://api.worldbank.org/v2/"
    page = json.loads(get(api + "country?format=json&per_page=400"))
    cs = page[1]; b.check("country list is complete", len(cs) == int(page[0]["total"]), f"{len(cs)} of {page[0]['total']}")
    b.table("countries", [("code", "text"), ("name", "text"), ("region", "text"), ("income_level", "text"), ("capital", "text"), ("longitude", "real"), ("latitude", "real"), ("is_group", "integer")],
            [(c["id"], c["name"].strip(), c["region"]["value"].strip(), c["incomeLevel"]["value"].strip(), c.get("capitalCity") or None, num(c.get("longitude")), num(c.get("latitude")), int(c["region"]["id"] == "NA")) for c in cs],
            "one row per country; is_group = 1 marks regions and income groups, leave them out when you add countries up", key=["code"])
    codes = {c["id"] for c in cs}; vals, meta, dropped, closed, silent = [], [], 0, [], 0
    for k, (ind, short) in enumerate(WB.items()):
        b.say(f"indicator {k + 1} of {len(WB)}: {short}")
        lic = stated_licence(ind); silent += not lic
        if lic and not re.match(r"cc[ -]?(by[ -]?4|0)", lic.lower()):
            closed.append(f"{short} ({lic})"); continue
        info = json.loads(get(api + f"indicator/{ind}?format=json"))[1][0]
        got, p, pages = [], 1, 1
        while p <= pages:
            j = json.loads(get(api + f"country/all/indicator/{ind}?format=json&per_page=20000&page={p}")); pages = int(j[0]["pages"]); got += j[1] or []; p += 1; time.sleep(0.4)
        b.check(f"{short}: every row arrived", len(got) == int(j[0]["total"]), f"{len(got)} of {j[0]['total']}")
        rows = [(r["countryiso3code"], ind, int(r["date"]), float(r["value"])) for r in got if r["value"] is not None and str(r["date"]).isdigit() and r["countryiso3code"] in codes]
        dropped += sum(1 for r in got if r["value"] is not None and r["countryiso3code"] not in codes)
        b.check(f"{short}: enough values", len(rows) > 500, len(rows)); vals += rows
        meta.append((ind, short, info.get("name"), info.get("sourceOrganization", "")[:600], (info.get("sourceNote") or "")[:1500], min(r[2] for r in rows), max(r[2] for r in rows), len(rows), j[0].get("lastupdated"), lic or "not stated separately"))
        time.sleep(0.4)
    b.table("indicators", [("indicator", "text"), ("label", "text"), ("full_name", "text"), ("original_source", "text"), ("definition", "text"), ("first_year", "integer"), ("last_year", "integer"), ("values_count", "integer"), ("last_updated", "text"), ("licence", "text")], meta, "what each indicator means and who measured it", key=["indicator"])
    b.table("values_by_year", [("code", "text"), ("indicator", "text"), ("year", "integer"), ("value", "real")], vals, "one number: country, indicator, year", key=["code", "indicator", "year"])
    b.links("values_by_year", "code", "countries", "code"); b.links("values_by_year", "indicator", "indicators", "indicator")
    q = "select value from values_by_year where code=? and indicator=? and year=?"
    b.between("US population 2020, in people", b.one(q, "USA", "SP.POP.TOTL", 2020), 3.2e8, 3.4e8)
    b.between("US GDP 2020, in dollars", b.one(q, "USA", "NY.GDP.MKTP.CD", 2020), 2.0e13, 2.2e13)
    s = b.one("select sum(value) from values_by_year v join countries c using(code) where is_group=0 and indicator='SP.POP.TOTL' and year=2020"); w = b.one(q, "WLD", "SP.POP.TOTL", 2020)
    b.check("countries add up to the world population (within 1%)", abs(s / w - 1) < 0.01, f"{s / w:.4f}")
    b.check("percentages stay between 0 and 100", b.one("select count(*) from values_by_year where indicator in ('SP.URB.TOTL.IN.ZS','IT.NET.USER.ZS','SE.ADT.LITR.ZS','SL.UEM.TOTL.ZS') and (value<0 or value>100.01)") == 0)
    b.c.execute("create view country_values as select c.name country, c.region, c.income_level, i.label indicator, v.year, v.value from values_by_year v join countries c using(code) join indicators i using(indicator) where c.is_group=0")
    return {"version": "World Bank update " + max(str(m[8]) for m in meta), "notes": f"{len(meta) - silent} of {len(meta)} indicators state their own open licence."
            + (f" Left out because their licence is not open: {', '.join(closed)}." if closed else "") + (f" {dropped} values for areas outside the country list were left out." if dropped else "")}


def us_treasury(b):
    base = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/"
    def pull(path):
        rows, p, total = [], 1, 1
        while p <= total:
            b.say(f"{path.rsplit('/', 1)[-1]}: page {p} of {total}")
            j = json.loads(get(f"{base}{path}?sort=record_date&page[size]=10000&page[number]={p}")); total = int(j["meta"]["total-pages"]); rows += j["data"]; p += 1; time.sleep(0.4)
        b.check(f"{path.rsplit('/', 1)[-1]}: every row arrived", len(rows) == int(j["meta"]["total-count"]), f"{len(rows)} of {j['meta']['total-count']}")
        return rows
    n = lambda v: None if v in (None, "", "null") else num(v)
    debt = pull("v2/accounting/od/debt_to_penny")
    b.table("national_debt", [("date", "text"), ("total", "real"), ("held_by_public", "real"), ("held_by_government", "real")], [(r["record_date"], n(r["tot_pub_debt_out_amt"]), n(r["debt_held_public_amt"]), n(r["intragov_hold_amt"])) for r in debt], "US national debt in dollars, one row per business day; the split is empty in the early years", key=["date"])
    b.check("the two parts add up to the total", b.one("select count(*) from national_debt where held_by_public>0 and held_by_government>0 and abs(held_by_public+held_by_government-total)>1") == 0)
    b.between("latest debt, in dollars", b.one("select total from national_debt order by date desc limit 1"), 3e13, 8e13)
    b.check("the debt figures are recent", b.one("select max(date) from national_debt") >= time.strftime("%Y-%m-%d", time.localtime(time.time() - 40 * 86400)), b.one("select max(date) from national_debt"))
    rates = pull("v2/accounting/od/avg_interest_rates")
    b.table("interest_rates", [("date", "text"), ("group_name", "text"), ("security", "text"), ("rate", "real")], sorted({(r["record_date"], r["security_type_desc"], r["security_desc"], n(r["avg_interest_rate_amt"])) for r in rates if n(r["avg_interest_rate_amt"]) is not None}), "average interest rate (%) the US pays on each kind of security, monthly")
    b.check("interest rates are plausible", b.one("select count(*) from interest_rates where rate<0 or rate>20") == 0, f"{b.one('select min(rate) from interest_rates')} to {b.one('select max(rate) from interest_rates')}")
    fx = pull("v1/accounting/od/rates_of_exchange")
    b.table("exchange_rates", [("date", "text"), ("country", "text"), ("currency", "text"), ("units_per_dollar", "real"), ("effective_date", "text")], [(r["record_date"], r["country"], r["currency"], n(r["exchange_rate"]) or None, r["effective_date"]) for r in fx], "official Treasury rate: units of the currency per US dollar, quarterly")
    b.check("no exchange rate is below zero", b.one("select count(*) from exchange_rates where units_per_dollar<0") == 0)
    zero = b.one("select count(*) from exchange_rates where units_per_dollar is null")      # published as 0.0 (Zimbabwe, 2019-09-30): not a rate
    b.check("almost every exchange rate is filled in", zero <= 5, f"{zero} published as zero or empty")
    b.between("euro zone, units per dollar at the latest date", b.one("select units_per_dollar from exchange_rates where country='Euro Zone' order by date desc limit 1"), 0.5, 1.5)
    return {"version": "up to " + b.one("select max(date) from national_debt"), "notes": f"{zero} exchange rate published as zero is stored as empty."}


def foods(b):
    known = "https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_sr_legacy_food_csv_2018-04.zip"
    b.say("downloading USDA SR Legacy (about 7 MB)")
    z = zipfile.ZipFile(io.BytesIO(get(known))); bad = z.testzip(); b.check("the archive is intact", bad is None, bad or "")
    names = {n.rsplit("/", 1)[-1]: n for n in z.namelist()}
    rd = lambda n: csv.DictReader(io.TextIOWrapper(z.open(names[n]), encoding="utf-8-sig"))
    cat = {r["id"]: r["description"] for r in rd("food_category.csv")}
    b.table("foods", [("food_id", "integer"), ("name", "text"), ("category", "text")], [(int(r["fdc_id"]), r["description"].strip(), cat.get(r["food_category_id"], "")) for r in rd("food.csv")], "one food; amounts are per 100 grams", key=["food_id", "name"])
    b.table("nutrients", [("nutrient_id", "integer"), ("nutrient", "text"), ("unit", "text")], [(int(r["id"]), r["name"], r["unit_name"]) for r in rd("nutrient.csv")], "one nutrient and its unit", key=["nutrient_id"])
    b.say("reading nutrient values")
    b.table("food_nutrients", [("food_id", "integer"), ("nutrient_id", "integer"), ("amount_per_100g", "real")], ((int(r["fdc_id"]), int(r["nutrient_id"]), num(r["amount"])) for r in rd("food_nutrient.csv") if num(r["amount"]) is not None), "how much of a nutrient is in 100 g of a food", key=["food_id", "nutrient_id"])
    b.table("portions", [("food_id", "integer"), ("amount", "real"), ("portion", "text"), ("grams", "real")], [(int(r["fdc_id"]), num(r["amount"]), (r.get("modifier") or r.get("portion_description") or "").strip(), num(r["gram_weight"])) for r in rd("food_portion.csv")], "household portions in grams (1 cup, 1 slice)")
    b.links("food_nutrients", "food_id", "foods", "food_id"); b.links("food_nutrients", "nutrient_id", "nutrients", "nutrient_id"); b.links("portions", "food_id", "foods", "food_id")
    b.between("number of foods", b.one("select count(*) from foods"), 7000, 9000)
    b.check("no food has more than 100 g of protein, fat or water per 100 g", b.one("select count(*) from food_nutrients join nutrients using(nutrient_id) where nutrient in ('Protein','Total lipid (fat)','Water') and (amount_per_100g>100.5 or amount_per_100g<0)") == 0)
    v = b.one("select amount_per_100g from food_nutrients join nutrients using(nutrient_id) join foods using(food_id) where name='Bananas, raw' and nutrient='Potassium, K'")
    b.between("potassium in raw bananas, mg per 100 g", v, 330, 390)
    b.c.executescript("""create index fn1 on food_nutrients(nutrient_id); create index fn2 on food_nutrients(food_id);
        create view food_facts as select f.name food, f.category, n.nutrient, x.amount_per_100g, n.unit from food_nutrients x join foods f using(food_id) join nutrients n using(nutrient_id);""")
    return {"version": "SR Legacy, April 2018 (final release)"}


def diseases(b):
    b.say("downloading the Disease Ontology (about 7 MB)")
    text = get("https://raw.githubusercontent.com/DiseaseOntology/HumanDiseaseOntology/main/src/ontology/doid.obo").decode("utf-8")
    ver = re.search(r"^data-version: (.+)$", text, re.M); lic = re.search(r"^remark: (.*CC0.*)$", text, re.M)
    b.check("the file itself states the CC0 licence", bool(lic))
    rows, syn, par, xr, old = [], [], [], [], 0
    val = lambda block, k: [m.strip() for m in re.findall(rf"^{k}: (.+)$", block, re.M)]
    for block in re.split(r"\n\n(?=\[)", text)[1:]:
        if not block.startswith("[Term]"):
            continue
        i = val(block, "id")[0]
        if not i.startswith("DOID:"):
            continue
        if "is_obsolete: true" in block:
            old += 1; continue
        d = re.search(r'^def: "((?:[^"\\]|\\.)*)"', block, re.M)
        rows.append((i, val(block, "name")[0], re.sub(r"\\(.)", r"\1", d.group(1)) if d else None))
        syn += [(i, re.sub(r"\\(.)", r"\1", a), k.lower()) for a, k in re.findall(r'^synonym: "((?:[^"\\]|\\.)*)" (EXACT|NARROW|BROAD|RELATED)', block, re.M)]
        par += [(i, m.split(" ")[0]) for m in val(block, "is_a") if m.startswith("DOID:")]
        for m in val(block, "xref"):
            s, _, c = m.split(" ")[0].partition(":")
            if c and not s.startswith("SNOMED"):                 # SNOMED CT has its own licence
                xr.append((i, s, c))
    ids = {r[0] for r in rows}
    b.table("diseases", [("disease_id", "text"), ("name", "text"), ("definition", "text")], rows, "one disease with its definition", key=["disease_id"])
    b.table("synonyms", [("disease_id", "text"), ("synonym", "text"), ("kind", "text")], sorted(set(syn)), "other names; kind 'exact' means the same disease")
    b.table("parents", [("disease_id", "text"), ("parent_id", "text")], sorted({p for p in par if p[1] in ids}), "the family tree: a disease and the group it belongs to")
    b.table("codes", [("disease_id", "text"), ("system", "text"), ("code", "text")], sorted(set(xr)), "the same disease in other systems (ICD10CM, MESH, MIM …)")
    for t in ("synonyms", "parents", "codes"):
        b.links(t, "disease_id", "diseases", "disease_id")
    b.links("parents", "parent_id", "diseases", "disease_id")
    b.between("number of diseases", len(rows), 9000, 25000)
    b.check("type 2 diabetes carries its ICD-10 code E11", b.one("select count(*) from codes where disease_id='DOID:9352' and system='ICD10CM' and code like 'E11%'") == 1)
    top = b.one("select count(*) from diseases d left join parents p using(disease_id) where p.parent_id is null")
    b.between("diseases without a parent (only the root and a few)", top, 1, 50)
    return {"version": ver.group(1) if ver else "", "notes": f"{old} retired entries and SNOMED codes were left out."}


def software(b):
    b.say("downloading software lifecycles")
    j = json.loads(get("https://endoflife.date/api/v1/products/full")); P = j["result"]
    b.check("product list is complete", len(P) == int(j.get("total", len(P))), f"{len(P)} of {j.get('total')}")
    b.table("products", [("product", "text"), ("name", "text"), ("category", "text"), ("page", "text")], [(p["name"], p["label"], p.get("category"), (p.get("links") or {}).get("html") or f"https://endoflife.date/{p['name']}") for p in P], "one product (Python, Windows, iPhone …)", key=["product"])
    day = lambda v: v if isinstance(v, str) and re.fullmatch(r"\d{4}-\d\d-\d\d", v) else None
    flag = lambda v: None if v is None else int(bool(v))
    b.table("releases", [("product", "text"), ("release", "text"), ("released", "text"), ("is_lts", "integer"), ("active_support_until", "text"), ("supported_until", "text"), ("is_ended", "integer"), ("latest_version", "text"), ("latest_date", "text")],
            [(p["name"], r["name"], day(r.get("releaseDate")), flag(r.get("isLts")), day(r.get("eoasFrom")), day(r.get("eolFrom")), flag(r.get("isEol")), (r.get("latest") or {}).get("name"), day((r.get("latest") or {}).get("date"))) for p in P for r in p["releases"]],
            "one release line: when it came out and when support ends", key=["product", "release"])
    b.links("releases", "product", "products", "product"); b.between("number of products", len(P), 300, 2000)
    b.check("Python 3.8 support ended in October 2024", str(b.one("select supported_until from releases where product='python' and release='3.8'")).startswith("2024-10"))
    b.say("downloading the exploited-vulnerability catalogue")
    k = json.loads(get("https://raw.githubusercontent.com/cisagov/kev-data/main/known_exploited_vulnerabilities.json")); V = k["vulnerabilities"]
    b.check("catalogue is complete", len(V) == int(k["count"]), f"{len(V)} of {k['count']}")
    b.table("exploited_vulnerabilities", [("cve", "text"), ("vendor", "text"), ("product", "text"), ("title", "text"), ("added", "text"), ("due", "text"), ("used_by_ransomware", "text"), ("weakness", "text"), ("description", "text"), ("action", "text")],
            [(v["cveID"], v["vendorProject"].strip(), v["product"].strip(), v["vulnerabilityName"], v["dateAdded"], v.get("dueDate"), v.get("knownRansomwareCampaignUse"), ", ".join(v.get("cwes") or []), v["shortDescription"], v["requiredAction"]) for v in V], "security holes that attackers are known to use, from the US agency CISA", key=["cve"])
    b.check("CVE numbers are well formed", b.one("select count(*) from exploited_vulnerabilities where cve not glob 'CVE-[0-9][0-9][0-9][0-9]-[0-9]*'") == 0)
    b.check("Log4Shell (CVE-2021-44228) is in the list", b.one("select count(*) from exploited_vulnerabilities where cve='CVE-2021-44228'") == 1)
    return {"version": f"lifecycles {str(j.get('generated_at', ''))[:10]}, CISA {k.get('catalogVersion')}"}


RECIPES = {
    "world-economy": {"run": world_economy, "title": "World economy and health", "topic": "finance", "about": "28 indicators for every country, from 1960: GDP, inflation, debt, population, health and education spending.",
        "licence": "CC BY 4.0 (credit required)", "licence_url": "https://data.worldbank.org/summary-terms-of-use", "source": "World Bank, World Development Indicators", "source_url": "https://data.worldbank.org",
        "examples": [("Inflation in Ukraine by year", "SELECT year, value FROM country_values WHERE country='Ukraine' AND indicator='Inflation (%)' AND year>=2000 ORDER BY year"),
                     ("Who spends most on health per person?", "SELECT country, value FROM country_values WHERE indicator='Health spending per person (US$)' AND year=2022 ORDER BY value DESC LIMIT 15"),
                     ("Life expectancy by income group", "SELECT income_level, ROUND(AVG(value),1) AS years FROM country_values WHERE indicator='Life expectancy (years)' AND year=2022 GROUP BY income_level ORDER BY years")]},
    "us-treasury": {"run": us_treasury, "title": "US debt, interest and exchange rates", "topic": "finance", "about": "The national debt day by day, the interest the US pays, and official exchange rates.",
        "licence": "Public domain (US government)", "licence_url": "https://fiscaldata.treasury.gov/about-us/", "source": "US Treasury, Fiscal Data", "source_url": "https://fiscaldata.treasury.gov",
        "examples": [("National debt at the end of each year (trillion $)", "SELECT substr(date,1,4) AS year, ROUND(total/1e12,2) AS trillion FROM national_debt WHERE date IN (SELECT MAX(date) FROM national_debt GROUP BY substr(date,1,4)) ORDER BY year"),
                     ("Interest rate on Treasury bills", "SELECT date, rate FROM interest_rates WHERE security='Treasury Bills' ORDER BY date"),
                     ("Ukrainian hryvnia per dollar", "SELECT date, units_per_dollar FROM exchange_rates WHERE country='Ukraine' ORDER BY date")]},
    "foods": {"run": foods, "title": "Foods and nutrients", "topic": "medicine", "about": "About 7,800 foods with vitamins, minerals, protein, fat and more per 100 grams.",
        "licence": "Public domain (CC0)", "licence_url": "https://fdc.nal.usda.gov/index.html", "source": "USDA FoodData Central, SR Legacy", "source_url": "https://fdc.nal.usda.gov",
        "examples": [("Foods richest in magnesium", "SELECT food, amount_per_100g AS mg FROM food_facts WHERE nutrient='Magnesium, Mg' ORDER BY mg DESC LIMIT 15"),
                     ("Average protein by food group", "SELECT category, ROUND(AVG(amount_per_100g),1) AS grams FROM food_facts WHERE nutrient='Protein' GROUP BY category ORDER BY grams DESC"),
                     ("Everything in a raw banana", "SELECT nutrient, amount_per_100g, unit FROM food_facts WHERE food='Bananas, raw' AND amount_per_100g>0 ORDER BY nutrient")]},
    "diseases": {"run": diseases, "title": "Diseases", "topic": "medicine", "about": "Human diseases with definitions, other names, family tree and codes such as ICD-10.",
        "licence": "Public domain (CC0)", "licence_url": "https://github.com/DiseaseOntology/HumanDiseaseOntology/blob/main/LICENSE", "source": "Human Disease Ontology", "source_url": "https://disease-ontology.org",
        "examples": [("Look up a disease", "SELECT name, definition FROM diseases WHERE name LIKE '%neuropathy%' LIMIT 50"),
                     ("Kinds of lung disease", "SELECT d.name FROM parents p JOIN diseases d USING(disease_id) JOIN diseases g ON g.disease_id=p.parent_id WHERE g.name='lung disease' ORDER BY 1"),
                     ("Groups with the most diseases", "SELECT g.name, COUNT(*) AS n FROM parents p JOIN diseases g ON g.disease_id=p.parent_id GROUP BY g.name ORDER BY n DESC LIMIT 15")]},
    "software": {"run": software, "title": "Software lifecycles and security holes", "topic": "IT", "about": "When software versions stop being supported, and which security holes attackers are using.",
        "licence": "MIT (lifecycles), CC0 (CISA)", "licence_url": "https://github.com/endoflife-date/endoflife.date/blob/master/LICENSE", "source": "endoflife.date and CISA KEV", "source_url": "https://endoflife.date",
        "examples": [("Vendors with the most exploited holes", "SELECT vendor, COUNT(*) AS holes FROM exploited_vulnerabilities GROUP BY vendor ORDER BY holes DESC LIMIT 15"),
                     ("New exploited holes per year", "SELECT substr(added,1,4) AS year, COUNT(*) AS holes FROM exploited_vulnerabilities GROUP BY year ORDER BY year"),
                     ("Support ending soon", "SELECT name, release, supported_until FROM releases JOIN products USING(product) WHERE supported_until BETWEEN date('now') AND date('now','+90 days') ORDER BY supported_until")]},
}
from . import health, markets, science  # noqa: E402
RECIPES.update(health.RECIPES); RECIPES.update(markets.RECIPES); RECIPES.update(science.RECIPES)
LOCAL = {"human-metabolism": {"title": "Human metabolism", "topic": "medicine", "about": "Metabolites, reactions, enzymes and the genes behind them, and 1,131 pathways.",
    "licence": "CC BY 4.0 (Human-GEM, credit required), CC0 (WikiPathways)", "licence_url": "https://github.com/SysBioChalmers/Human-GEM/blob/main/LICENSE.md", "source": "Human-GEM and WikiPathways", "source_url": "https://github.com/SysBioChalmers/Human-GEM",
    "version": "Human-GEM 2.2.0", "collected": "2026-12-27 00:20", "notes": "A research model, not medical advice.", "checks": [], "table_notes": {},
    "examples": [{"title": "Most connected metabolites", "sql": "SELECT m.name, COUNT(*) AS reactions FROM reaction_metabolites r JOIN metabolites m ON m.metabolite_id=r.metabolite_id GROUP BY m.name ORDER BY 2 DESC LIMIT 15"},
                 {"title": "Largest pathways", "sql": "SELECT p.name, COUNT(*) AS genes FROM pathway_genes g JOIN pathways p ON p.pathway_id=g.pathway_id GROUP BY p.pathway_id ORDER BY genes DESC LIMIT 15"}]}}
ORDER = ["health-survey", "medicines", "medical-relations", "diseases", "foods", "human-metabolism", "world-economy", "us-treasury", "markets", "science-facts", "software"]


def _tables(c):
    out = []
    for n, k in c.execute("select name,type from sqlite_master where type in ('table','view') and name not like 'sqlite_%' order by type, rowid"):
        out.append({"name": n, "kind": k, "columns": [r[1] for r in c.execute(f'pragma table_info("{n}")')], "rows": c.execute(f'select count(*) from "{n}"').fetchone()[0] if k == "table" else None})
    return out


def collect(d, name, say=lambda m: None):
    """Build beside the old version, check, swap. Returns the dataset card."""
    name = _name(name); rec = RECIPES[name]; folder = root(d) / name; folder.mkdir(exist_ok=True)
    new, live = folder / f"{name}.new.sqlite", folder / f"{name}.sqlite"
    new.unlink(missing_ok=True); b = Build(new, say)
    try:
        extra = rec["run"](b) or {}
        b.c.commit(); say("checking")
        b.check("the database file is sound", b.one("pragma integrity_check") == "ok")
        if live.exists():
            o = sqlite3.connect(f"file:{live.as_posix()}?mode=ro", uri=True)
            try:
                old = {t["name"]: t["rows"] for t in _tables(o) if t["kind"] == "table"}
            finally:
                o.close()
            for t in _tables(b.c):
                if t["kind"] == "table" and old.get(t["name"]):
                    b.check(f"{t['name']} did not shrink", t["rows"] >= 0.9 * old[t["name"]], f"{old[t['name']]} before, {t['rows']} now")
        b.c.execute("vacuum"); tabs = _tables(b.c)
    except BaseException:
        b.c.close(); new.unlink(missing_ok=True); raise
    b.c.close()
    card = {"name": name, **{k: rec[k] for k in ("title", "topic", "about", "licence", "licence_url", "source", "source_url")}, "collected": time.strftime("%Y-%m-%d %H:%M"), **extra,
            "table_notes": b.about, "tables": tabs, "checks": b.checks, "examples": [{"title": t, "sql": q} for t, q in rec["examples"]]}
    with _lock:
        for k in range(20):
            try:
                new.replace(live); break
            except PermissionError:                 # Windows: a query is reading the old file
                if k == 19:
                    raise
                time.sleep(0.5)
        (folder / "dataset.json").write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8")
    return card


def start(d, names):
    todo = [n for n in names if n in RECIPES and JOBS.get(n, {}).get("state") not in ("waiting", "running")]
    for n in todo:
        JOBS[n] = {"state": "waiting", "message": "waiting"}
    def work():
        for n in todo:
            j = JOBS[n] = {"state": "running", "message": "starting"}
            try:
                card = collect(d, n, lambda m: j.update(message=m)); j.update(state="done", message=f"{len(card['checks'])} checks passed")
            except CheckFailed as e:
                j.update(state="failed", message=f"not accepted, the old data stays: {e}")
            except Exception as e:
                j.update(state="failed", message=f"{type(e).__name__}: {e}"[:300])
    if todo:
        threading.Thread(target=work, daemon=True).start()
    return todo


def listing(d):
    have = {p.name for p in root(d).iterdir() if p.is_dir()}
    out = []
    for n in list(dict.fromkeys(ORDER + sorted(have))):
        folder = root(d) / n; card = None
        if n in LOCAL and (folder / f"{n}.sqlite").exists() and not (folder / "dataset.json").exists():
            adopt(d, n, LOCAL[n])
        if (folder / f"{n}.sqlite").exists():
            try:
                card = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                card = {"name": n, "title": n, "about": "", "tables": [], "checks": [], "examples": []}
            card["bytes"] = (folder / f"{n}.sqlite").stat().st_size; card["ready"] = True
        elif n in RECIPES:
            card = {"name": n, "ready": False, **{k: RECIPES[n][k] for k in ("title", "topic", "about", "licence", "licence_url", "source", "source_url")}}
        if card:
            out.append({**card, "can_update": n in RECIPES, "job": JOBS.get(n)})
    return out


READ = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, getattr(sqlite3, "SQLITE_RECURSIVE", 33)}


def query(d, name, sql, limit=1000, seconds=10):
    name = _name(name); f = root(d) / name / f"{name}.sqlite"
    if not f.exists():
        raise ValueError("this dataset is not collected yet")
    c = sqlite3.connect(f"file:{f.as_posix()}?mode=ro", uri=True, timeout=5)
    try:
        c.set_authorizer(lambda a, x, y, *_: sqlite3.SQLITE_OK if a in READ and not (a == sqlite3.SQLITE_FUNCTION and str(y).lower() in ("load_extension", "readfile", "writefile")) else sqlite3.SQLITE_DENY)
        t0 = time.time(); c.set_progress_handler(lambda: int(time.time() - t0 > seconds), 20000)
        try:
            cur = c.execute(sql.strip().rstrip(";")); rows = cur.fetchmany(limit + 1)
        except sqlite3.DatabaseError as e:
            m = str(e)
            raise ValueError("only reading is allowed here (SELECT …)" if "not authorized" in m or "prohibited" in m else f"the query took longer than {seconds} seconds" if "interrupted" in m else m)
        if cur.description is None:
            raise ValueError("write a query that starts with SELECT")
        return {"columns": [x[0] for x in cur.description], "rows": [list(r) for r in rows[:limit]], "more": len(rows) > limit, "seconds": round(time.time() - t0, 2)}
    finally:
        c.close()


def as_csv(d, name, sql):
    r = query(d, name, sql, limit=1_000_000, seconds=60)
    o = io.StringIO(newline=""); w = csv.writer(o); w.writerow(r["columns"]); w.writerows(r["rows"])
    return {"csv": o.getvalue(), "rows": len(r["rows"]), "more": r["more"]}


def adopt(d, name, card):
    """Write the card of a dataset that was built by a script (human-metabolism)."""
    f = root(d) / name / f"{name}.sqlite"; c = sqlite3.connect(f"file:{f.as_posix()}?mode=ro", uri=True)
    try:
        card = {**card, "name": name, "tables": _tables(c)}
    finally:
        c.close()
    (f.parent / "dataset.json").write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8")
    return card
