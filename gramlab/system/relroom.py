"""The Relations tab: runs relate.py on the health survey or on the user's own table, keeps the results and the user's
hypotheses, and connects them with what is already known (Wikidata) and with medicine labels (openFDA).

Files: <data>/user/relations/<table>__<outcome>.json (results), hypotheses.jsonl, tables/<name>.csv + <name>.places.json
"""
import json, re, sqlite3, threading, time
from pathlib import Path
from . import relate

JOB = {"state": "idle", "message": ""}
_open, _lock = {}, threading.Lock()
SURVEY = "health-survey"
OUTCOMES = ["systolic", "diastolic", "pulse", "hba1c", "cholesterol", "hdl", "crp", "depression_score", "sleep_hours", "bmi", "creatinine", "uric_acid", "hemoglobin", "vitamin_d", "diabetes", "heart_failure", "coronary_disease", "stroke"]
# survey column -> how the lists of known relations name it, and which body sign on a medicine label belongs to it
CONCEPT = {"systolic": r"hypertension|high blood pressure", "diastolic": r"hypertension|high blood pressure", "told_hypertension": r"hypertension", "hba1c": r"diabetes|hyperglyc", "diabetes": r"diabetes", "depression_score": r"depress", "bmi": r"obes|overweight", "waist": r"obes",
           "cholesterol": r"cholesterol|hyperlipid|dyslipid", "cholesterol_medicine": r"cholesterol", "crp": r"inflammation", "creatinine": r"kidney|renal", "uric_acid": r"gout|hyperuric", "hemoglobin": r"an[a]?emia", "ever_smoked": r"smok|tobacco", "smokes_now": r"smok|tobacco", "drinks_per_day": r"alcohol",
           "sleep_hours": r"sleep|insomnia", "sitting_minutes": r"sedentary|physical inactivity|lack of exercise", "heart_failure": r"heart failure", "coronary_disease": r"coronary|ischemic heart", "stroke": r"stroke", "asthma": r"asthma", "cancer": r"^cancer$|neoplasm", "age": r"^(?:old age|ageing|aging|age|senescence)$", "female": r"^(?:female|woman)$", "education": r"education", "income": r"poverty|income|socioeconomic", "vitamin_d": r"vitamin d", "medicines": r"polypharmacy"}
SIGN = {"systolic": "blood pressure", "diastolic": "blood pressure", "pulse": "pulse", "bmi": "weight", "hba1c": "blood sugar", "depression_score": "mood", "sleep_hours": "sleep", "hemoglobin": "hemoglobin", "white_cells": "white blood cells", "creatinine": "kidney function"}


def folder(d):
    p = Path(d) / "user" / "relations"; (p / "tables").mkdir(parents=True, exist_ok=True); return p


def _safe(n):
    n = re.sub(r"[^A-Za-z0-9 _.=-]+", " ", str(n)).strip()[:80]
    if not n or n.startswith("."):
        raise ValueError("a name is needed")
    return n


def rows(d, name, sql, *a):
    f = Path(d) / "datasets" / name / f"{name}.sqlite"
    if not f.exists():
        return []
    c = sqlite3.connect(f"file:{f.as_posix()}?mode=ro", uri=True, timeout=5)
    try:
        c.create_function("regexp", 2, lambda p, v: v is not None and re.search(p, v, re.I) is not None); return c.execute(sql, a).fetchall()
    finally:
        c.close()


def known(d, x, y):
    """How the list of known relations connects two survey columns, or None."""
    a, b = CONCEPT.get(x), CONCEPT.get(y)
    if not a or not b or a == b:
        return None
    r = rows(d, "medical-relations", "select subject, relation, object from relations where relation in ('has risk factor','has cause','has symptom') and ((subject regexp ? and object regexp ?) or (subject regexp ? and object regexp ?)) order by relation='has symptom', length(subject)+length(object) limit 1", b, a, a, b)
    return f"{r[0][0]} {r[0][1]} {r[0][2]} (Wikidata)" if r else None


def save_table(d, name, text):
    name = _safe(re.sub(r"\.(csv|tsv|txt)$", "", str(name), flags=re.I)); text = text.replace("\t", ",") if text.split("\n", 1)[0].count("\t") > text.split("\n", 1)[0].count(",") else text; T = relate.from_csv(text)
    (folder(d) / "tables" / f"{name}.csv").write_text(text, encoding="utf-8"); _open.pop(name, None); return {"name": name, "columns": len(T.c), "rows": T.n, "notes": T.notes}


def table(d, name):
    f = Path(d) / "datasets" / SURVEY / f"{SURVEY}.sqlite" if name == SURVEY else folder(d) / "tables" / f"{_safe(name)}.csv"; pl = folder(d) / "tables" / f"{_safe(name)}.places.json"
    if not f.exists():
        raise ValueError("collect the health survey first (Data tab)" if name == SURVEY else "no such table")
    stamp = (f.stat().st_mtime, pl.stat().st_mtime if pl.exists() else 0)
    with _lock:
        if name not in _open or _open[name][0] != stamp:
            T = relate.from_dataset(d) if name == SURVEY else relate.from_csv(f.read_text(encoding="utf-8"))
            for k, v in (json.loads(pl.read_text(encoding="utf-8")) if pl.exists() else {}).items():
                for c in T.c:
                    if T.meta[c].get("of", c) == k:
                        T.meta[c]["place"] = v
            _open.clear(); _open[name] = (stamp, T)                      # one table in memory at a time
        return _open[name][1]


def set_places(d, name, places):
    (folder(d) / "tables" / f"{_safe(name)}.places.json").write_text(json.dumps({str(k): (int(v) if v is not None and str(v) != "" else None) for k, v in places.items()}), encoding="utf-8")


def result_file(d, name, outcome): return folder(d) / f"{_safe(name)}__{re.sub(r'[^A-Za-z0-9_-]+', '-', outcome)}.json"


def result(d, name, outcome):
    f = result_file(d, name, outcome); return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def overview(d):
    tabs = ([SURVEY] if (Path(d) / "datasets" / SURVEY / f"{SURVEY}.sqlite").exists() else []) + sorted(f.stem for f in (folder(d) / "tables").glob("*.csv"))
    return {"tables": tabs, "job": dict(JOB), "ideas": ideas(d), "done": sorted(f.stem.split("__", 1) for f in folder(d).glob("*__*.json"))}


def columns(d, name):
    T = table(d, name); return {"rows": T.n, "notes": T.notes, "places": relate.PLACES, "columns": [{"name": k, "words": T.words(k), "of": T.meta[k].get("of", k), "unit": T.meta[k]["unit"], "told_by": T.meta[k]["told_by"], "place": T.place(k), "filled": round(100 * float((T.c[k] == T.c[k]).mean())), "yesno": T.binary(k)} for k in T.c]}


def scan(d, name, outcomes):
    """In the background: one result file per outcome."""
    if JOB["state"] == "running":
        raise ValueError("a search is already running")
    T = table(d, name); todo = [y for y in outcomes if y in T.c]
    if not todo:
        raise ValueError("choose an outcome")
    JOB.update(state="running", message="starting", outcome=todo[0])

    def work():
        try:
            for i, y in enumerate(todo):
                pre = f"{T.words(y)} ({i + 1} of {len(todo)}): " if len(todo) > 1 else ""; A = relate.Relations(T, y, known=(lambda a, b: known(d, a, b)) if name == SURVEY else None, say=lambda m: JOB.update(message=pre + m, outcome=y)); r = A.scan(); r["table"] = name; f = result_file(d, name, y); f.with_suffix(".tmp").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8"); f.with_suffix(".tmp").replace(f)
            JOB.update(state="done", message=f"{len(todo)} outcome{'s' if len(todo) > 1 else ''} searched")
        except Exception as e:
            JOB.update(state="failed", message=f"{type(e).__name__}: {e}")
    threading.Thread(target=work, daemon=True).start()


# ------------------------------------------------------------------ the user's own hypotheses
def ideas(d):
    f = folder(d) / "hypotheses.jsonl"; return [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()][-60:] if f.exists() else []


def idea(d, name, x, y, way="any", note=""):
    """Test one hypothesis: 'x goes with higher / lower y'."""
    T = table(d, name)
    if x not in T.c or y not in T.c or x == y:
        raise ValueError("choose two different columns")
    A = relate.Relations(T, y, [x], known=(lambda a, b: known(d, a, b)) if name == SURVEY else None)
    if x in A.same:
        raise ValueError("these two columns are the same measurement")
    r = A.scan()["relations"][0]; v = r["verdict"]; e = r.get("after_all", 0) or 0; fits = way == "any" or (e > 0) == (way == "higher")
    answer = {"holds": "supported" if fits else "the opposite is seen", "curve": "partly: too little and too much both matter", "turns around": "supported, although it looks the opposite at first" if fits else "the opposite is seen among comparable people", "redirected": "a real pattern, but another factor may be the real one", "explained": "not supported: another factor explains it", "explained by age and sex": "not supported: age and sex explain it", "runs the other way": "cannot be judged: this is a result of the outcome", "needs the assumption": "open: visible only after an assumption about treatment", "not confirmed": "open: seen once, not confirmed in other people", "no link": "not supported"}.get(v, "too little data")
    out = {"when": time.strftime("%Y-%m-%d %H:%M"), "table": name, "x": T.words(x), "y": T.words(y), "x_col": x, "y_col": y, "way": way, "note": str(note)[:300], "answer": answer, "unit": A.unit, "relation": r}
    with open(folder(d) / "hypotheses.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(out, ensure_ascii=False) + "\n")
    return out


def case(d, name, y, values, medicines=""):
    """Which relations can apply to one case, and which of the case's medicines name this sign on their label."""
    found = result(d, name, y)
    if not found:
        raise ValueError("search this outcome first, then try a case")
    T = table(d, name); vals = {k: float(v) for k, v in values.items() if k in T.c and v not in (None, "")}; out = relate.Relations(T, y).case(vals, found)
    if SIGN.get(y):
        out["medicines"] = label_effects(d, [m.strip().lower() for m in re.split(r"[,;\n]", medicines or "") if m.strip()], SIGN[y])
    return out


def label_effects(d, names, sign):
    from .health import base_name
    out = []
    for n in names[:20]:
        k = base_name(n); hit = rows(d, "medicines", "select medicine from medicines where medicine=? or lower(brands) regexp ? limit 1", k, rf"\b{re.escape(n)}\b")
        if not hit:
            out.append({"medicine": n, "found": False}); continue
        e = rows(d, "medicines", "select direction, section, sentence from effects where medicine=? and indicator=?", hit[0][0], sign); out.append({"medicine": hit[0][0], "found": True, "effects": [{"direction": a, "section": b, "sentence": c} for a, b, c in e]})
    return out


# ------------------------------------------------------------------ answers for the chat
ASK = {"systolic": r"(?:high |upper |systolic )?blood pressure|hypertension", "hba1c": r"blood sugar|hba1c|glucose", "cholesterol": r"(?:total |high )?cholesterol", "hdl": r"hdl(?: cholesterol)?", "pulse": r"pulse|heart rate", "bmi": r"body mass index|bmi|body weight|obesity", "depression_score": r"depression(?: score)?|mood", "sleep_hours": r"sleep(?: duration| hours)?", "crp": r"inflammation|crp|c-reactive protein", "creatinine": r"creatinine", "uric_acid": r"uric acid", "hemoglobin": r"hemoglobin|haemoglobin", "vitamin_d": r"vitamin d(?: level)?s?", "diabetes": r"diabetes", "stroke": r"stroke", "heart_failure": r"heart failure", "coronary_disease": r"coronary (?:heart |artery )?disease"}
UP, DOWN = r"raises?|increases?|elevates?", r"lowers?|reduces?|decreases?"


def answer(d, q):
    """'what affects blood pressure', 'which medicines raise blood sugar', 'can prednisone raise blood sugar' -> (text, title, why, kind) or None."""
    any_y = "|".join(f"(?P<{k}>{p})" for k, p in ASK.items())
    m = re.fullmatch(rf"(?:what|which)(?: are)?(?: the)?(?: main)? ?(?:factors?|things?)? ?(?:that )?(?:can |could |may )?(?:affects?|affecting|influences?|influencing|goes with|go with|is linked (?:to|with)|are linked (?:to|with)|associated with|(?P<up>{UP})|(?P<down>{DOWN})) (?:the |my |a person's )?(?:{any_y})(?: in (?:people|adults|the population|the us))?", q)
    if m:
        y = next(k for k in ASK if m.group(k)); r = result(d, SURVEY, y)
        if not r:
            return None
        L = [x for x in r["relations"] if x["verdict"] in ("holds", "curve") and x["place"] != relate.PLACES[6]]; L = [x for x in L if not (m.group("up") and x["verdict"] == "holds" and x["after_all"] < 0) and not (m.group("down") and x["verdict"] == "holds" and x["after_all"] > 0)]; seen, keep = set(), []
        for x in L:
            if x["words"] not in seen:
                keep.append(x); seen |= {x["words"], *x.get("cannot_separate", [])}
        if not keep:
            return None
        w = r["words"]; line = lambda x: (f"• {x['words']}: {'lowest' if x['shape'].startswith('lowest') else 'highest'} near {x['turns_at']:g}, " + ("rising" if x["shape"].startswith("lowest") else "falling") + " on both sides" if x["verdict"] == "curve" else f"• {x['words']}: {x['after_all']:+.1f} {r['unit']} {x['per']}") + f" (evidence {x['score']:g} of 10)"
        weak = [x for x in r["relations"] if x["verdict"] in ("redirected", "explained", "explained by age and sex")][:3]
        text = f"In {r['people']:,} US adults, {w} goes with:\n" + "\n".join(line(x) for x in keep[:7]) + ("\n\nLooks connected, but mostly belongs to something else: " + "; ".join(x["words"] + (f" ({', '.join(a for a, _ in x['explained_by'][:2])})" if x["explained_by"] else "") for x in weak) + "." if weak else "") + "\n\nThese are links in survey data, not proof of cause, and not medical advice.\nSource: CDC, NHANES 2017-2020 and 2021-2023, own calculation (Relations tab)."
        return text, w, f"relations search of {r['when']}", "relations"
    sign = {"blood pressure": r"blood pressure", "pulse": r"pulse|heart rate", "weight": r"(?:body )?weight", "blood sugar": r"blood sugar|glucose", "potassium": r"potassium", "sodium": r"sodium"}; any_s = "|".join(f"(?P<{k.replace(' ', '_')}>{p})" for k, p in sign.items())
    m = re.fullmatch(rf"(?:what|which) (?:medicines?|medications?|drugs?) (?:can |could |may )?(?:(?P<up>{UP})|(?P<down>{DOWN})) (?:the )?(?:{any_s})", q)
    if m:
        s = next(k for k in sign if m.group(k.replace(" ", "_"))); way = "up" if m.group("up") else "down"; got = rows(d, "medicines", "select e.medicine, coalesce(m.class,'') from effects e join medicines m using(medicine) where indicator=? and direction=? order by e.section='side effects and warnings' desc, e.medicine", s, way)
        if not got:
            return None
        return f"The labels of {len(got)} medicine{'s' if len(got) > 1 else ''} in my table name {'higher' if way == 'up' else 'lower'} {s} as a possible side effect, often a rare one. Those that also warn about it come first: " + ", ".join(a for a, _ in got[:25]) + ("…" if len(got) > 25 else "") + ".\n\nA listed side effect is possible, not certain. Do not change a medicine without your doctor.\nSource: US drug labels (openFDA). The full list with sentences is in the Data tab.", s, "medicine labels", "medicines"
    m = re.fullmatch(rf"(?:can|does|could|may|do) (?P<med>[a-z][a-z0-9 -]{{2,40}}?) (?:affect|change|(?P<up>raise|increase|elevate)|(?P<down>lower|reduce|decrease)) (?:the |my )?(?:{any_s})", q)
    if m:
        s = next(k for k in sign if m.group(k.replace(" ", "_"))); r = label_effects(d, [m.group("med").strip()], s)[0]
        if not r["found"]:
            return None
        use = rows(d, "medicines", "select text from label_text where medicine=? and section='used for'", r["medicine"]); want = "up" if m.group("up") else "down" if m.group("down") else None; E = [e for e in r["effects"] if want is None or e["direction"] == want]; other = [e for e in r["effects"] if e not in E]
        text = (f"Yes, possibly: the US label of {r['medicine']} names it.\n“{E[0]['sentence']}”" if E else f"I did not find {'higher' if want == 'up' else 'lower' if want == 'down' else 'a change of'} {s} among the side effects on the US label of {r['medicine']}" + (f"; it names {'higher' if other[0]['direction'] == 'up' else 'lower'} {s}" if other else "") + ". That does not mean it cannot happen: I read the label by simple rules and can miss things.") + (f"\n\nUsed for: {' '.join(re.sub(r'^[0-9. ]*INDICATIONS(?: (?:AND|&) USAGE)?[: ]*', '', use[0][0]).split()[:45])}…" if use else "")
        return text + "\n\nNot medical advice: ask your doctor or pharmacist before changing anything.\nSource: US drug label (openFDA).", r["medicine"], "medicine label", "medicines"
    return None
