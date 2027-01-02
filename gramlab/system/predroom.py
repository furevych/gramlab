"""The Predict tab: keeps tables, runs tabular.learn in the background, keeps results, models and prediction files under <data>/predict."""
import base64, csv, io, json, os, pickle, re, threading, time
from . import tabular as tb

JOB = {}


def root(d): p = d / "predict"; (p / "tables").mkdir(parents=True, exist_ok=True); (p / "runs").mkdir(exist_ok=True); return p


def clean(name):
    n = re.sub(r"[^\w .-]+", "", str(name)).strip(" .")[:80]
    if not n: raise ValueError("a name is needed")
    return n


def table(d, name):
    p = root(d) / "tables" / clean(name)
    if not p.exists(): raise ValueError(f"there is no table '{name}'")
    return tb.read_table(p.read_bytes())


def save(d, name, data_b64):
    b = base64.b64decode(data_b64); name = clean(name)
    if len(b) > 300_000_000: raise ValueError("the file is larger than 300 MB")
    if b[:2] == b"PK" or b[:4] == b"%PDF": raise ValueError("save the table as CSV first (in Excel: Save as, CSV UTF-8)")
    T = tb.read_table(b); (root(d) / "tables" / name).write_bytes(b); return describe(name, T)


def describe(name, T):
    n = len(next(iter(T.values()))); C = []
    for k, v in T.items():
        c = tb.look(k, v)
        try: c["could_be"] = tb.SAY[tb.kind_of(v)] if c["type"] not in ("id", "text") else None
        except ValueError: c["could_be"] = None
        C.append(c)
    return {"table": name, "rows": n, "columns": C}


def listing(d):
    r = root(d); runs = []
    for p in sorted((r / "runs").glob("*/result.json"), key=lambda p: -p.stat().st_mtime):
        j = json.loads(p.read_text(encoding="utf-8")); runs.append({"name": p.parent.name, "target": j["target"], "kind": j["kind_words"], "rows": j["rows"], "when": j["when"], "better": j["methods"][-1]["better_than_nothing"], "to_predict": j["to_predict"]})
    return {"tables": sorted(p.name for p in (r / "tables").iterdir()), "runs": runs, "job": dict(JOB), "folder": str(r)}


def csv_text(ids, P):
    f = io.StringIO(); w = csv.writer(f, lineterminator="\n"); w.writerow([*ids, *P]); w.writerows(zip(*ids.values(), *([f"{x:.6g}" if isinstance(x, float) else x for x in (v.tolist() if hasattr(v, "tolist") else v)] for v in P.values()))); return f.getvalue()


def ids_of(T):
    """the columns that say which row it is; without one, the row number"""
    I = {k: v for k, v in T.items() if tb.look(k, v)["type"] == "id"}; return dict(list(I.items())[:2]) or {"row": list(range(1, len(next(iter(T.values()))) + 1))}


def start(d, o):
    if JOB.get("state") == "running": raise ValueError("a run is going on; wait for it")
    train, target = o["train"], o["target"]; T = table(d, train); test = table(d, o["test"]) if o.get("test") else None; name = clean(o.get("name") or f"{re.sub(r'[.](csv|tsv|txt)$', '', train)} {target}"); JOB.clear(); JOB.update(state="running", message="starting", name=name, started=time.time())
    if target not in T: JOB.clear(); raise ValueError(f"there is no column '{target}'")
    def work():
        try:
            JOB.update(message="getting the strong partners (LightGBM, CatBoost, XGBoost; only the first time)")
            try: miss = tb.partners(install=True)
            except Exception: miss = list(tb.PARTNERS)          # without internet gramlab's own four methods do the work
            if miss: JOB.update(message=f"not available here: {', '.join(miss)}")
            res, pred, model = tb.learn(T, target, test, leave=tuple(o.get("leave") or ()), group=o.get("group") or None, order=o.get("order") or None, minutes=float(o.get("minutes") or 15), say=lambda m: JOB.update(message=m))
            f = root(d) / "runs" / name; f.mkdir(exist_ok=True); res.update(when=time.strftime("%Y-%m-%d %H:%M"), train=train, test=o.get("test") or None, leave=list(o.get("leave") or ()))
            if pred is not None:
                Q = test if test is not None else {k: [x for x, a in zip(v, T[target]) if a.lower() in tb.EMPTY] for k, v in T.items() if k != target}; (f / "predictions.csv").write_text(csv_text(ids_of(Q), pred), encoding="utf-8")
            elif (f / "predictions.csv").exists(): (f / "predictions.csv").unlink()
            with open(f / "model.pkl", "wb") as h: pickle.dump(model, h)
            (f / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8"); JOB.update(state="done", message=f"ready in {res['minutes']} minutes")
        except ValueError as e: JOB.update(state="failed", message=str(e)[:300])
        except Exception as e:
            import traceback
            traceback.print_exc(); JOB.update(state="failed", message=f"{type(e).__name__}: {e}"[:300])
    threading.Thread(target=work, daemon=True).start(); return dict(JOB)


def result(d, name): return json.loads((root(d) / "runs" / clean(name) / "result.json").read_text(encoding="utf-8"))


def predictions(d, name):
    p = root(d) / "runs" / clean(name) / "predictions.csv"
    if not p.exists(): raise ValueError("this run had nothing to predict: choose a second table in 'New cases'")
    return {"name": f"{clean(name)} predictions.csv", "text": p.read_text(encoding="utf-8")}


def shaped(d, name, sample):
    """the predictions in the form of a competition's sample file"""
    P = tb.read_table(predictions(d, name)["text"].encode()); res = result(d, name); ids = [k for k in P if k not in (res["target"], "low (80%)", "high (80%)") and not k.startswith("chance of ")]; S = table(d, sample)
    key = list(S)[0] if list(S)[0] in ids else ids[0]; num = lambda k: [float(x) for x in P[k]] if k.startswith("chance of ") or res["kind"] == "number" else P[k]
    return {"name": f"{clean(name)} submission.csv", "text": csv_text({}, tb.submission(res, P[key], {k: num(k) for k in P if k not in ids}, S))}


def new_cases(d, name, tab):
    """the kept model on another table"""
    with open(root(d) / "runs" / clean(name) / "model.pkl", "rb") as h: m = pickle.load(h)          # written by start(), on this computer
    T = table(d, tab); need = [c["name"] for c in m["result"]["columns"] if c["type"] not in ("id", "constant")]; lost = [c for c in need if c not in T]
    if len(lost) > len(need) / 2: raise ValueError(f"the table lacks most of the columns: {', '.join(lost[:6])}")
    return {"name": f"{clean(name)} - {re.sub(r'[.](csv|tsv|txt)$', '', tab)}.csv", "text": csv_text(ids_of(T), tb.apply(m, T)), "missing": lost}


def handle(d, o):
    a = o.get("action", "list")
    try:
        if a == "upload": return save(d, o["name"], o["data_b64"])
        if a == "columns": return describe(o["table"], table(d, o["table"]))
        if a == "start": return start(d, o)
        if a == "status": return dict(JOB)
        if a == "result": return result(d, o["name"])
        if a == "predictions": return predictions(d, o["name"])
        if a == "submission": return shaped(d, o["name"], o["sample"])
        if a == "new": return new_cases(d, o["name"], o["table"])
        return listing(d)
    except (ValueError, KeyError, FileNotFoundError) as e: return {"error": f"missing: {e}" if isinstance(e, KeyError) else str(e)}
