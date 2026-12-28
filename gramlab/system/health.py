"""Health datasets for the data room: people (NHANES), medicines (FDA labels), known medical relations (Wikidata).

NHANES is the CDC survey that examines a sample of the US population: blood pressure measured by a device, laboratory
values, and what the person says about sleep, mood and habits. Two rounds are kept apart (2017-March 2020 and August
2021-August 2023) so that a relation found in one can be tested on different people in the other.
"""
import json, math, re, struct, time, urllib.error, urllib.parse


# ------------------------------------------------------------------ SAS transport files (the format CDC publishes)
def ibm(b):
    """IBM/360 floating point, 2 to 8 bytes; None for a SAS missing value."""
    b = b.ljust(8, b"\0")
    if b[1:] == b"\0" * 7 and b[0] != 0 and (b[0] in (0x2E, 0x5F) or 0x41 <= b[0] <= 0x5A):
        return None
    m = int.from_bytes(b[1:], "big")
    return 0.0 if m == 0 else (-1 if b[0] & 0x80 else 1) * m * 16.0 ** ((b[0] & 0x7F) - 64 - 14)


def read_xpt(b):
    """[{column: value}], {column: label} of a version 5 transport file."""
    if not b.startswith(b"HEADER RECORD*******LIBRARY HEADER RECORD!!!!!!!"):
        raise ValueError("not a SAS transport file (the site may have sent a web page)")
    i = b.index(b"HEADER RECORD*******NAMESTR HEADER RECORD!!!!!!!"); n = int(b[i + 54:i + 58]); i += 80; size = 140; cols = []
    for k in range(n):
        r = b[i + k * size:i + (k + 1) * size]; kind, _, width = struct.unpack(">hhh", r[:6])
        cols.append((r[8:16].decode("latin-1").strip(), r[16:56].decode("latin-1").strip(), kind, width, struct.unpack(">i", r[84:88])[0]))
    i += n * size; i += -i % 80
    if not b[i:].startswith(b"HEADER RECORD*******OBS"):
        raise ValueError("unexpected transport file layout")
    i += 80; row = sum(c[3] for c in cols); out = []
    end = len(b)
    while i + row <= end:
        r = b[i:i + row]; i += row
        if not r.strip(b" "):                                                  # blank padding of the last 80-byte card
            continue
        out.append({c[0]: (ibm(r[c[4]:c[4] + c[3]]) if c[2] == 1 else r[c[4]:c[4] + c[3]].decode("latin-1").strip()) for c in cols})
    return out, {c[0]: c[1] for c in cols}


# ------------------------------------------------------------------ NHANES
CDC = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{file}.xpt"
ROUNDS = {"2017-2020": ("2017", "P_{}"), "2021-2023": ("2021", "{}_L")}
yes = lambda v: 1.0 if v == 1 else 0.0 if v == 2 else None
def rng(lo, hi): return lambda v: v if v is not None and lo <= v <= hi else None
def mean(*v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None

# column, words for people, unit, who says it, place in the order of events, file, source columns (first that exists), how to read it
# place: 0 given at birth, 1 background, 2 habits, 3 body, 4 conditions, 5 treatment, 6 measurements of today
PEOPLE = [
    ("age", "age", "years", "record", 0, "DEMO", ["RIDAGEYR"], rng(0, 80)),
    ("female", "being a woman", "yes/no", "record", 0, "DEMO", ["RIAGENDR"], lambda v: {1: 0.0, 2: 1.0}.get(v)),
    ("education", "education (1 to 5)", "steps", "patient", 1, "DEMO", ["DMDEDUC2"], rng(1, 5)),
    ("income", "family income compared with the poverty line", "times", "patient", 1, "DEMO", ["INDFMPIR"], rng(0, 5)),
    ("ever_smoked", "having smoked 100 cigarettes or more", "yes/no", "patient", 2, "SMQ", ["SMQ020"], yes),
    ("smokes_now", "smoking now", "yes/no", "patient", 2, "SMQ", ["SMQ040"], None),
    ("drinks_per_day", "alcoholic drinks on a drinking day", "drinks", "patient", 2, "ALQ", ["ALQ130"], rng(0, 15)),
    ("sleep_hours", "sleep on work days", "hours", "patient", 2, "SLQ", ["SLD012"], rng(2, 14)),
    ("sitting_minutes", "time spent sitting", "minutes a day", "patient", 2, "PAQ", ["PAD680"], rng(0, 1380)),
    ("bmi", "body mass index", "kg/m2", "instrument", 3, "BMX", ["BMXBMI"], rng(10, 100)),
    ("waist", "waist", "cm", "instrument", 3, "BMX", ["BMXWAIST"], rng(40, 200)),
    ("depression_score", "depression score (PHQ-9, 0 to 27)", "points", "patient", 4, "DPQ", ["DPQ010"], None),
    ("diabetes", "diabetes told by a doctor", "yes/no", "patient", 4, "DIQ", ["DIQ010"], lambda v: {1: 1.0, 2: 0.0, 3: 0.0}.get(v)),
    ("told_hypertension", "high blood pressure told by a doctor", "yes/no", "patient", 4, "BPQ", ["BPQ020"], yes),
    ("asthma", "asthma told by a doctor", "yes/no", "patient", 4, "MCQ", ["MCQ010"], yes),
    ("heart_failure", "heart failure told by a doctor", "yes/no", "patient", 4, "MCQ", ["MCQ160B"], yes),
    ("coronary_disease", "coronary heart disease told by a doctor", "yes/no", "patient", 4, "MCQ", ["MCQ160C"], yes),
    ("stroke", "stroke told by a doctor", "yes/no", "patient", 4, "MCQ", ["MCQ160F"], yes),
    ("cancer", "cancer told by a doctor", "yes/no", "patient", 4, "MCQ", ["MCQ220"], yes),
    ("bp_medicine", "taking medicine for blood pressure", "yes/no", "patient", 5, "BPQ", ["BPQ150", "BPQ050A"], None),
    ("cholesterol_medicine", "taking medicine for cholesterol", "yes/no", "patient", 5, "BPQ", ["BPQ101D", "BPQ100D"], None),
    ("medicines", "number of prescription medicines", "count", "patient", 5, "RXQ_RX", ["RXQ050", "RXDCOUNT"], None),
    ("systolic", "upper blood pressure", "mmHg", "instrument", 6, "BPXO", ["BPXOSY1", "BPXOSY2", "BPXOSY3"], None),
    ("diastolic", "lower blood pressure", "mmHg", "instrument", 6, "BPXO", ["BPXODI1", "BPXODI2", "BPXODI3"], None),
    ("pulse", "pulse", "beats a minute", "instrument", 6, "BPXO", ["BPXOPLS1", "BPXOPLS2", "BPXOPLS3"], None),
    ("hba1c", "HbA1c (average blood sugar)", "%", "laboratory", 6, "GHB", ["LBXGH"], rng(2, 20)),
    ("cholesterol", "total cholesterol", "mg/dL", "laboratory", 6, "TCHOL", ["LBXTC"], rng(50, 900)),
    ("hdl", "HDL cholesterol", "mg/dL", "laboratory", 6, "HDL", ["LBDHDD"], rng(3, 250)),
    ("crp", "C-reactive protein (inflammation)", "mg/L", "laboratory", 6, "HSCRP", ["LBXHSCRP"], rng(0, 400)),
    ("hemoglobin", "hemoglobin", "g/dL", "laboratory", 6, "CBC", ["LBXHGB"], rng(3, 25)),
    ("white_cells", "white blood cells", "1000/uL", "laboratory", 6, "CBC", ["LBXWBCSI"], rng(0.5, 100)),
    ("creatinine", "creatinine (kidney)", "mg/dL", "laboratory", 6, "BIOPRO", ["LBXSCR"], rng(0.1, 25)),
    ("uric_acid", "uric acid", "mg/dL", "laboratory", 6, "BIOPRO", ["LBXSUA"], rng(0.3, 20)),
    ("vitamin_d", "vitamin D", "nmol/L", "laboratory", 6, "VID", ["LBXVIDMS"], rng(5, 500)),
]
# said or given BECAUSE of a measurement: such a column cannot be a reason for it, and is never used to correct for others
BECAUSE = {"told_hypertension": "systolic diastolic", "bp_medicine": "systolic diastolic", "diabetes": "hba1c", "cholesterol_medicine": "cholesterol hdl", "medicines": "*"}
SAME = {"systolic": "diastolic", "diastolic": "systolic"}                         # one measurement written as two numbers
# ASSUMPTION: what the measurement would be without the medicine (+15/+10 mmHg and total cholesterol / 0.8 are the usual values in population
# studies; leaving treatment out hides real factors: Tobin et al. 2005, doi 10.1002/sim.2165). The result as measured is always shown beside it.
TREATED = {"systolic": "bp_medicine + 15", "diastolic": "bp_medicine + 10", "cholesterol": "cholesterol_medicine / 0.8"}
NEEDED = {"DEMO", "BPXO", "BMX", "BPQ", "DIQ", "RXQ_RX"}                          # without these the dataset is not built


def nhanes(b, get=None):
    from .datasets import get as fetch, CheckFailed
    get = get or fetch; people, meds, notes, seen = [], [], [], {}
    for rnd, (year, pat) in ROUNDS.items():
        T, L = {}, {}
        for f in dict.fromkeys(c[5] for c in PEOPLE):
            b.say(f"{rnd}: {f}")
            try:
                rows, lab = read_xpt(get(CDC.format(year=year, file=pat.format(f))))
            except (RuntimeError, ValueError) as e:
                if f in NEEDED:
                    raise CheckFailed(f"{rnd} {f}: {e}")
                notes.append(f"{rnd}: file {f} was not available"); continue
            time.sleep(0.5)
            L.update({f"{f}.{k}": v for k, v in lab.items()})
            if f == "RXQ_RX" and rnd == "2017-2020":                             # one row per medicine in this round
                one = {}
                for r in rows:
                    s = int(r["SEQN"]); one.setdefault(s, r)
                    name = (r.get("RXDDRUG") or "").strip()
                    if name and name not in ("55555", "77777", "99999"):
                        meds.append((s, name.lower(), r.get("RXDDAYS") if (r.get("RXDDAYS") or 0) < 77777 else None, (r.get("RXDRSC1") or "").strip() or None))
                T[f] = one
            else:
                T[f] = {int(r["SEQN"]): r for r in rows}
        for s, dm in T["DEMO"].items():
            if (dm.get("RIDAGEYR") or 0) < 20:
                continue
            G = lambda f, c: T.get(f, {}).get(s, {}).get(c); rec = {}
            for name, _, _, _, _, f, src, how in PEOPLE:
                if how:
                    v = next((G(f, c) for c in src if G(f, c) is not None), None); rec[name] = how(v) if v is not None else None
            sm = G("SMQ", "SMQ040"); rec["smokes_now"] = 1.0 if sm in (1, 2) else 0.0 if sm == 3 or rec["ever_smoked"] == 0 else None
            q = [G("DPQ", f"DPQ0{k}0") for k in range(1, 10)]; q = [round(x) for x in q if x is not None]
            rec["depression_score"] = float(sum(q)) if len(q) == 9 and max(q) <= 3 else None
            ask = lambda f, new, old: G(f, new) if G(f, new) is not None else G(f, old)
            t = ask("BPQ", "BPQ150", "BPQ050A"); rec["bp_medicine"] = 1.0 if t == 1 else 0.0 if t == 2 or rec["told_hypertension"] == 0 else None
            t = ask("BPQ", "BPQ101D", "BPQ100D"); rec["cholesterol_medicine"] = 1.0 if t == 1 else 0.0 if t == 2 or G("BPQ", "BPQ080") == 2 or G("BPQ", "BPQ090D") == 2 else None
            used, cnt = ask("RXQ_RX", "RXQ033", "RXDUSE"), ask("RXQ_RX", "RXQ050", "RXDCOUNT")
            rec["medicines"] = 0.0 if used == 2 else cnt if cnt is not None and cnt < 77 else None
            for name, st, lo, hi in (("systolic", "BPXOSY", 50, 270), ("diastolic", "BPXODI", 20, 170), ("pulse", "BPXOPLS", 30, 200)):
                rec[name] = mean(*[rng(lo, hi)(G("BPXO", f"{st}{k}")) for k in (1, 2, 3)])
            exam = dm.get("WTMECPRP") if dm.get("WTMECPRP") is not None else dm.get("WTMEC2YR")
            blood = next((x["WTPH2YR"] for x in (T.get(f, {}).get(s, {}) for f in ("GHB", "TCHOL", "CBC")) if x.get("WTPH2YR") is not None), exam)
            people.append((s, rnd, *[rec[c[0]] for c in PEOPLE], exam, blood, dm.get("SDMVSTRA"), dm.get("SDMVPSU")))
        seen[rnd] = L
    have = {p[0] for p in people}; meds = [m for m in dict.fromkeys(meds) if m[0] in have]
    b.table("people", [("person", "integer"), ("round", "text")] + [(c[0], "real") for c in PEOPLE] + [("weight_exam", "real"), ("weight_blood", "real"), ("stratum", "integer"), ("cluster", "integer")], people, "one adult (20+) per row; empty means not measured or not answered", key=["person"])
    b.table("medicines", [("person", "integer"), ("medicine", "text"), ("days_taken", "real"), ("reason_icd10", "text")], meds, "medicines by name, only in the 2017-2020 round (CDC did not publish names for 2021-2023)")
    lab = lambda f, src: "; ".join(f"{r}: {c} = {L[f'{f}.{c}']}" for r, L in seen.items() for c in src if f"{f}.{c}" in L)
    b.table("columns", [("name", "text"), ("words", "text"), ("unit", "text"), ("told_by", "text"), ("place", "integer"), ("because_of", "text"), ("same_as", "text"), ("treated", "text"), ("source", "text")], [(c[0], c[1], c[2], c[3], c[4], BECAUSE.get(c[0]), SAME.get(c[0]), TREATED.get(c[0]), lab(c[5], c[6])) for c in PEOPLE], "what every column means, who says it, and its place in the order of events (0 birth … 6 measured today)", key=["name"])
    b.links("medicines", "person", "people", "person")
    n = {r: b.one("select count(*) from people where round=?", r) for r in ROUNDS}
    b.between("adults in 2017-2020", n["2017-2020"], 8500, 10000); b.between("adults in 2021-2023", n["2021-2023"], 7000, 9500)
    for r in ROUNDS:
        w = lambda c: b.one(f"select sum({c}*weight_exam)/sum(weight_exam) from people where round=? and {c} is not null and weight_exam>0", r)
        b.between(f"{r}: average upper pressure", w("systolic"), 115, 130); b.between(f"{r}: average BMI", w("bmi"), 28, 31.5)
        b.between(f"{r}: adults with BMI 30 or more (CDC reports about 40-42%)", b.one("select 100*sum((bmi>=30)*weight_exam)/sum(weight_exam) from people where round=? and bmi is not null and weight_exam>0", r), 37, 45)
        b.between(f"{r}: average HbA1c", w("hba1c"), 5.3, 6.1); b.between(f"{r}: women, %", 100 * w("female"), 49, 54); b.between(f"{r}: diabetes told by a doctor, %", 100 * w("diabetes"), 9, 15)
    empty = [c[0] for c in PEOPLE for r in ROUNDS if not b.one(f"select count({c[0]}) from people where round=?", r)]
    if empty:
        notes.append("no values in one of the rounds: " + ", ".join(sorted(set(empty))))
    top = b.one("select medicine from medicines group by medicine order by count(*) desc limit 1"); b.check("the most common medicines look right", top in ("atorvastatin", "lisinopril", "amlodipine", "metformin", "levothyroxine"), top)
    return {"version": "2017-March 2020 and August 2021-August 2023", "notes": " ".join(notes + ["Percentages for the population need the weights; the relations engine uses them."])}


# ------------------------------------------------------------------ medicines: the official US labels (openFDA, CC0)
FDA = "https://api.fda.gov/drug/label.json?"
SALT = re.compile(r"\b(?:hydrochlorides?|hcl|sodium|potassium|calcium|magnesium|maleate|tartrate|succinate|besylate|mesylate|sulfate|fumarate|acetate|phosphate|citrate|bromide|hydrobromide|nitrate|dihydrate|monohydrate|trihydrate|hemihydrate|disodium|dipotassium|medoxomil|bitartrate|tromethamine|er|extended.release|delayed.release|tablets?|capsules?|injection|solution|usp)\b", re.I)
# indicator -> (words that say it goes up, words that say it goes down)
SIGNS = {"blood pressure": (r"hypertension|hypertensive|(?:increase[sd]?|elevat\w+|raise[sd]?|rise)(?: in| of)?(?: the)? (?:systolic |arterial )?blood pressure|blood pressure increased", r"hypotension|(?:decrease[sd]?|reduc\w+|lower\w*|fall)(?: in| of)?(?: the)? (?:systolic |arterial )?blood pressure"),
         "pulse": (r"tachycardia|increased heart rate|heart rate increased", r"bradycardia|decreased heart rate|heart rate decreased"),
         "weight": (r"weight gain|weight increased|increased weight", r"weight loss|weight decreased|decreased weight|anorexia"),
         "blood sugar": (r"hyperglyc[a]?emia|increased blood glucose|blood glucose increased", r"hypoglyc[a]?emia"),
         "potassium": (r"hyperkal[a]?emia", r"hypokal[a]?emia"), "sodium": (r"hypernatr[a]?emia", r"hyponatr[a]?emia"),
         "mood": (r"mania|euphori\w+", r"depression|depressed mood|suicidal"), "sleep": (r"somnolence|drowsiness|sedation", r"insomnia"),
         "QT interval": (r"QTc? (?:interval )?prolong\w*|prolong\w* (?:of )?(?:the )?QTc?|torsade", None), "liver enzymes": (r"(?:ALT|AST|transaminases?|liver enzymes?)[^.;]{0,40}(?:increas|elevat)\w*|(?:increas|elevat)\w*[^.;]{0,40}(?:ALT|AST|transaminases?|liver enzymes?)|hepatotoxicity", None),
         "white blood cells": (r"leukocytosis", r"neutropenia|leukopenia"), "hemoglobin": (None, r"an[a]?emia"), "tiredness": (r"fatigue|asthenia", None), "nausea": (r"nausea", None), "kidney function": (None, r"renal (?:failure|impairment|insufficiency)|nephrotoxicity|acute kidney injury")}
NOT = re.compile(r"\b(?:no|not|without|nor|neither|history of|pre-?existing|patients with|who have|treat(?:ment|ing)? (?:of|for)|indicated for|risk of overdose)\b[^.;]{0,60}$", re.I)


OTHER = re.compile(r"\b(?:intracranial|cranial|pulmonary|portal|ocular|intra-?ocular|venous|renovascular|signs of|symptoms of|risk of|neonatal|maternal)(?: arterial)?\s+$", re.I)      # intracranial hypertension is not blood pressure


STUDIED = re.compile(r"^\w*\s*(?:\w+\s+)?(?:patients?|population|subjects?|adults?|volunteers|trials?|stud(?:y|ies))\b", re.I)     # "evaluated in 1243 hypertensive patients" is not a side effect
TESTED = re.compile(r"\b(?:evaluated|studied|tested|clinical trials?|clinical stud\w+|experience|exposed)\b", re.I)


def base_name(n):
    n = SALT.sub(" ", str(n).lower().replace(" and ", "; ")); return "; ".join(sorted(" ".join(p.split()) for p in re.split(r"[;,/]", n) if p.strip()))


def side_effects(text):
    """[(indicator, up/down, sentence)] listed in a label section, leaving out negated and patient-history mentions."""
    out, seen = [], set()
    for s in re.split(r"(?<=[.;])\s+(?=[A-Z(])", " ".join(str(text).split())):
        for ind, (up, down) in SIGNS.items():
            for way, pat in (("up", up), ("down", down)):
                if not pat or (ind, way) in seen:
                    continue
                m = next((m for m in re.finditer(rf"\b(?:{pat})", s, re.I) if not NOT.search(s[:m.start()]) and not OTHER.search(s[:m.start()]) and not STUDIED.search(s[m.end():]) and not (m.group(0).lower().startswith("hypertens") and re.search(r"\b(?:adult|pediatric|essential|treated|for|in)\s+$", s[:m.start()], re.I) and TESTED.search(s[m.end():m.end() + 160] + " " + s[max(0, m.start() - 160):m.start()]))), None)
                if m:
                    seen.add((ind, way)); a, z = max(0, m.start() - 90), min(len(s), m.end() + 90); a = s.find(" ", a) + 1 if a else 0; z = s.rfind(" ", m.end(), z) if z < len(s) else z; out.append((ind, way, ("… " if a else "") + s[a:z if z > 0 else None].strip() + (" …" if 0 < z < len(s) else "")))
    return out


def medicines(b, get=None, want=450):
    from .datasets import get as fetch
    get = get or fetch
    old = stored(b)
    if old:                                                                    # labels read in the last 30 days: read the stored text again, no download
        rows, text = old; eff = []; T = {}
        for m, sec_, x in text:
            T.setdefault(m, {})[sec_] = x
        for m, s in T.items():
            eff += listed(m, s.get("side effects", ""), s.get("warnings", ""))
        return finish(b, rows, eff, text, want)
    b.say("reading the list of prescription medicines")
    q = lambda **k: json.loads(get(FDA + urllib.parse.urlencode(k), tries=3))
    names = [r["term"] for r in q(search='openfda.product_type:"HUMAN PRESCRIPTION DRUG"', count="openfda.generic_name.exact", limit=1000)["results"]]
    first = {}
    for n in names:
        k = base_name(n)
        if k and k.count(";") < 2:
            first.setdefault(k, n)
    rows, eff, text, miss = [], [], [], 0
    for i, (k, n) in enumerate(list(first.items())[:want]):
        if i % 10 == 0:
            b.say(f"label {i} of {min(want, len(first))}")
        try:
            res = q(search=f'openfda.generic_name.exact:"{n}" AND openfda.product_type:"HUMAN PRESCRIPTION DRUG"', limit=3)["results"]
        except RuntimeError:
            miss += 1; time.sleep(1)
            if miss > 40:
                raise
            continue
        time.sleep(0.35)                                                       # openFDA: at most 240 requests a minute, 1,000 a day without a key
        r = max(res, key=lambda x: sum(len(" ".join(v)) for f, v in x.items() if isinstance(v, list) and f in ("adverse_reactions", "drug_interactions", "indications_and_usage", "warnings_and_cautions", "warnings")))
        o = r.get("openfda", {}); sec = lambda *f: " ".join(" ".join(r[x]) for x in f if isinstance(r.get(x), list)).strip()
        clean = lambda v: "; ".join(re.sub(r" \[[A-Za-z]+\]$", "", x) for x in v or []) or None
        rows.append((k, n.lower(), clean(o.get("pharm_class_epc")), clean(o.get("pharm_class_moa")), "; ".join(o.get("route", [])).lower() or None, "; ".join(o.get("brand_name", [])[:3]) or None, r.get("effective_time"), 1 if r.get("boxed_warning") else 0, r.get("set_id") or r.get("id")))
        for name, s in (("used for", sec("indications_and_usage")), ("boxed warning", sec("boxed_warning")), ("interactions", sec("drug_interactions")), ("must not be used", sec("contraindications")), ("side effects", sec("adverse_reactions")), ("warnings", sec("warnings_and_cautions", "warnings"))):
            if s:
                text.append((k, name, s[:60000]))
        eff += listed(k, sec("adverse_reactions"), sec("warnings_and_cautions", "warnings"))
    return finish(b, rows, eff, text, want)


def listed(k, side, warn):
    found = {}
    for where, s in (("side effects", side), ("warnings", warn)):
        for ind, way, sent in side_effects(s):
            old = found.get((ind, way)); found[(ind, way)] = (k, ind, way, "side effects and warnings" if old else where, (old or (0, 0, 0, 0, sent))[4][:400])
    return list(found.values())


def stored(b, days=30):
    """The labels already on this computer, when they are recent and complete."""
    import sqlite3
    from pathlib import Path
    f = Path(b.path).with_name("medicines.sqlite")
    if not f.exists() or time.time() - f.stat().st_mtime > days * 86400:
        return None
    c = sqlite3.connect(f"file:{f.as_posix()}?mode=ro", uri=True)
    try:
        text = c.execute("select medicine, section, text from label_text").fetchall(); return (c.execute("select * from medicines").fetchall(), text) if sum(t[1] == "side effects" for t in text) > 300 else None
    except sqlite3.DatabaseError:
        return None
    finally:
        c.close()


def finish(b, rows, eff, text, want):
    b.table("medicines", [("medicine", "text"), ("label_name", "text"), ("class", "text"), ("mechanism", "text"), ("route", "text"), ("brands", "text"), ("label_date", "text"), ("boxed_warning", "integer"), ("label_id", "text")], rows, "one medicine per row, from one US prescription label", key=["medicine"])
    b.table("effects", [("medicine", "text"), ("indicator", "text"), ("direction", "text"), ("section", "text"), ("sentence", "text")], eff, "side effects that the label names, with the sentence. A listed side effect is possible, not certain, and labels do not say how often here")
    b.table("label_text", [("medicine", "text"), ("section", "text"), ("text", "text")], text, "the label's own words: what it is used for, boxed warning, interactions, when it must not be used, side effects, warnings")
    b.links("effects", "medicine", "medicines", "medicine"); b.links("label_text", "medicine", "medicines", "medicine")
    b.between("number of medicines", len(rows), 0.7 * want, 1.01 * want); have = {r[0] for r in rows}; wrong = b.one("select count(*) from effects e join medicines m using(medicine) where indicator='blood pressure' and direction='up' and section='side effects' and (class like '%Angiotensin%' or class like '%Calcium Channel%') ")
    b.say(f"{wrong} pressure medicines still name higher pressure"); b.check("common medicines are present", {"lisinopril", "metformin", "atorvastatin", "amlodipine", "sertraline"} <= have, ", ".join(sorted({"lisinopril", "metformin", "atorvastatin", "amlodipine", "sertraline"} - have)))
    b.check("lisinopril's label names low blood pressure", b.one("select count(*) from effects where medicine='lisinopril' and indicator='blood pressure' and direction='down'") == 1)
    b.check("metformin has a boxed warning", b.one("select boxed_warning from medicines where medicine='metformin'") == 1)
    b.between("medicines with a class, %", 100 * b.one("select count(class) from medicines") / len(rows), 40, 100)
    return {"version": time.strftime("%Y-%m-%d"), "notes": "Taken from labels by fixed rules, so single sentences can be misread. Not medical advice; openFDA says not to rely on it for care decisions."}


# ------------------------------------------------------------------ known relations (Wikidata, CC0)
SPARQL = "https://query.wikidata.org/sparql?format=json&query="
LINKS = [("treats", "P2175", ""), ("has symptom", "P780", ""), ("has risk factor", "P5642", ""), ("has cause", "P828", "?a wdt:P699 [] ."), ("interacts with", "P769", ""), ("has side effect", "P1909", "")]


def known(b, get=None):
    from .datasets import get as fetch
    get = get or fetch; rows, count = set(), {}
    for rel, p, extra in LINKS:
        b.say(f"reading: {rel}")
        q = f'SELECT ?a ?al ?b ?bl WHERE {{ {extra} ?a wdt:{p} ?b . ?a rdfs:label ?al . FILTER(LANG(?al)="en") ?b rdfs:label ?bl . FILTER(LANG(?bl)="en") }}'
        got = [(r["a"]["value"].rsplit("/", 1)[-1], r["al"]["value"], rel, r["b"]["value"].rsplit("/", 1)[-1], r["bl"]["value"]) for r in json.loads(get(SPARQL + urllib.parse.quote(q), tries=3))["results"]["bindings"]]
        rows |= {g for g in got if g[0] != g[3]}; count[rel] = len(got); time.sleep(65)
    b.table("relations", [("subject_id", "text"), ("subject", "text"), ("relation", "text"), ("object_id", "text"), ("object", "text")], sorted(rows), "one stated relation per row: subject - relation - object", key=["subject_id", "relation", "object_id"])
    for rel, lo in (("treats", 3000), ("has symptom", 1500), ("has risk factor", 200), ("has cause", 300), ("interacts with", 500)):
        b.between(f"relations '{rel}'", count[rel], lo, 200000)
    got = b.one("select group_concat(object, ', ') from relations where lower(subject)='metformin' and relation='treats'") or ""; b.check("metformin treats a kind of diabetes", "diabet" in got.lower(), got[:120] or "nothing found for metformin")
    return {"version": time.strftime("%Y-%m-%d"), "notes": "Written by volunteers: useful as a list of ideas already known, not as proof."}


RECIPES = {
    "health-survey": {"title": "US health survey (NHANES)", "topic": "medicine", "run": nhanes, "about": "Adults examined by the CDC in 2017-2020 and 2021-2023: blood pressure, laboratory values, sleep, mood, habits, illnesses and medicines. Made for the relations tool: find a pattern in one round, test it in the other.",
                      "licence": "US government data, public domain", "licence_url": "https://www.cdc.gov/other/agencymaterials.html", "source": "CDC / National Center for Health Statistics", "source_url": "https://wwwn.cdc.gov/nchs/nhanes/",
                      "examples": [("Upper pressure by age group (weighted)", "select round, cast(age/10 as int)*10 as age_from, count(*) as people, round(sum(systolic*weight_exam)/sum(weight_exam),1) as upper_pressure from people where systolic is not null and weight_exam>0 group by 1,2"), ("Most common medicines", "select medicine, count(*) as people from medicines group by 1 order by 2 desc limit 30"), ("What the columns mean", "select * from columns")]},
    "medicines": {"title": "Medicines (US labels)", "topic": "medicine", "run": medicines, "about": "About 450 prescription medicines: class, use, interactions, warnings, and which body signs each one can push up or down.",
                  "licence": "CC0 1.0", "licence_url": "https://open.fda.gov/license/", "source": "openFDA drug labels", "source_url": "https://open.fda.gov/apis/drug/label/",
                  "examples": [("Medicines that can raise blood pressure", "select e.medicine, m.class, e.sentence from effects e join medicines m using(medicine) where indicator='blood pressure' and direction='up' order by 1"), ("Everything one medicine can change", "select indicator, direction, section, sentence from effects where medicine='prednisone'")]},
    "medical-relations": {"title": "Known medical relations", "topic": "medicine", "run": known, "about": "What treats what, symptoms, risk factors, causes and interactions, as one long list of stated relations. Used to say whether a pattern found in data is already known.",
                          "licence": "CC0 1.0", "licence_url": "https://www.wikidata.org/wiki/Wikidata:Licensing", "source": "Wikidata", "source_url": "https://www.wikidata.org/",
                          "examples": [("Risk factors of hypertension", "select object from relations where subject like '%hypertension%' and relation='has risk factor'"), ("Symptoms shared by two diseases", "select a.object from relations a join relations b on a.object_id=b.object_id where a.subject='major depressive disorder' and b.subject='hypothyroidism' and a.relation='has symptom' and b.relation='has symptom'")]},
}
