"""python -m lab.check <module> [--seeds 8] [--first 1000]      marks a module on made-up patients with known truth.
Points: right verdict 1; right verdict with the right way needed where a way exists; unsure 0; wrong -1; a false alarm on noise -1."""
import argparse, importlib, json, time, warnings
import numpy as np
from . import truth as T
from .table import check_findings

QUIET = {"not real", "unsure", "cannot tell"}


def mark(t, truth, F):
    got, right, wrong, unsure, false, notes = {}, 0, 0, 0, 0, []
    for f in F:
        k = f["factor"]; got[tuple(sorted(k)) if isinstance(k, (list, tuple)) else k] = f
    for k, want in truth.items():
        f = got.get(tuple(sorted(k)) if isinstance(k, tuple) else k)
        if f is None or f["verdict"] == "unsure":
            if f is not None and "unsure" in want["ok"]:
                right += 1
            else:
                unsure += 1; notes.append(f"{k}: no answer")
        elif f["verdict"] in want["ok"] and (want["way"] is None or f["verdict"] not in ("real", "opposite") or f.get("way") == want["way"]):
            right += 1
            if want.get("group") and want["group"] not in json.dumps(f.get("group") or {}):
                notes.append(f"{k}: right, but the group was not named")
        else:
            wrong += 1; notes.append(f"{k}: said {f['verdict']} {f.get('way') or ''}".strip())
    for k, f in got.items():
        names = k if isinstance(k, tuple) else (k,)
        if k not in truth and k not in {tuple(sorted(x)) for x in truth if isinstance(x, tuple)} and f["verdict"] not in QUIET and not (len(names) == 1 and k in ("age", "female") and "age" in truth):
            false += 1; notes.append(f"{'+'.join(names)}: false alarm ({f['verdict']})")
    return right, wrong, unsure, false, notes


def run(name, seeds=8, first=1000, n=4000):
    m = importlib.import_module(f"lab.modules.{name}"); rows, total = [], np.zeros(5)
    for scene in T.SCENES:
        s, notes, t0 = np.zeros(4), [], time.time()
        for k in range(seeds):
            t, truth = scene(first + k, n)
            hidden = {a: v.copy() for a, v in t.values.items()}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); F = check_findings(t, m.run(t))
            assert all(np.array_equal(hidden[a], t.values[a], equal_nan=True) for a in hidden), "a module must not change the table"
            r = mark(t, truth, F); s += r[:4]; notes += r[4]
        c = {a: notes.count(a) for a in dict.fromkeys(notes)}; rows.append({"scene": scene.__name__, "right": int(s[0]), "wrong": int(s[1]), "no answer": int(s[2]), "false alarms": int(s[3]), "seconds each": round((time.time() - t0) / seeds, 1), "most common trouble": "; ".join(f"{a} x{b}" for a, b in sorted(c.items(), key=lambda q: -q[1])[:2])}); total[:4] += s
    asked = total[0] + total[1] + total[2]
    return {"module": name, "seeds": f"{first}-{first + seeds - 1}", "points": round(float(100 * (total[0] - total[1] - total[3]) / asked), 1), "right_%": round(float(100 * total[0] / asked), 1), "wrong": int(total[1]), "false_alarms": int(total[3]), "scenes": rows}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("module"); ap.add_argument("--seeds", type=int, default=8); ap.add_argument("--first", type=int, default=1000); ap.add_argument("--json", action="store_true"); a = ap.parse_args(); R = run(a.module, a.seeds, a.first)
    if a.json:
        print(json.dumps(R, indent=1)); return
    print(f"{R['module']}: {R['points']} points of 100 | right {R['right_%']}% | wrong {R['wrong']} | false alarms {R['false_alarms']} | seeds {R['seeds']}\n"); print(f"{'scene':22}{'right':>6}{'wrong':>6}{'none':>6}{'false':>6}{'sec':>6}  trouble")
    for r in R["scenes"]:
        print(f"{r['scene']:22}{r['right']:6}{r['wrong']:6}{r['no answer']:6}{r['false alarms']:6}{r['seconds each']:6}  {r['most common trouble']}")


if __name__ == "__main__":
    main()
