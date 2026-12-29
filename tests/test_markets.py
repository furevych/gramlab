"""The market tools on a made-up market whose true effects are known, and the collector on pages in the publishers' form.
Run: python tests/test_markets.py"""
import datetime as dt, json, re, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from gramlab.system import datasets as D, impact as I, markets as M

ENG = [m.capitalize() for m in M.LONG]


def world(seed, years=20, effect=True):
    """inflation surprise: +6 bp on the 2-year per 0.1, dollar +0.15% ; jobs: only larger swings on the day, no direction ; oil: nothing at all"""
    g = np.random.default_rng(seed); day = dt.date(2004, 1, 1); days = []
    while len(days) < years * 252:
        if day.weekday() < 5: days.append(day.isoformat())
        day += dt.timedelta(1)
    vol = np.exp(np.cumsum(g.normal(0, .03, len(days)))); vol = np.clip(vol / np.median(vol), .5, 2.5); y2, dollar, oil, ev, infl = g.normal(0, 4, len(days)) * vol, g.normal(0, .35, len(days)) * vol, g.normal(0, 2, len(days)), [], 2.0
    for i in range(30, len(days), 21):
        prev = infl; infl = round(prev + g.normal(0, .25) - .1 * (prev - 2), 1); x = infl - prev; ev.append({"day": days[i], "kind": "cpi", "about": days[i][:7], "value": infl, "previous": prev})
        if effect: y2[i] += 60 * x; dollar[i] += 1.5 * x
        j = i + 8
        if j < len(days):
            ev.append({"day": days[j], "kind": "jobs", "about": days[j][:7], "value": float(g.normal(150, 80)), "previous": 150.0}); y2[j] *= 2 if effect else 1
    P = {"y2": 4 + np.cumsum(y2) / 100 * .5, "y10": 4.5 + np.cumsum(g.normal(0, 4, len(days))) / 200, "y3m": 3 + np.cumsum(g.normal(0, 2, len(days))) / 200, "dollar": 100 * np.exp(np.cumsum(dollar) / 100), "wti": 60 * np.exp(np.cumsum(oil) / 100)}
    return I.Market({s: list(zip(days, v)) for s, v in P.items()}, ev, {"y2": "bp", "y10": "bp", "y3m": "bp", "dollar": "pct", "wti": "pct"})


def test_tools():
    ok = []
    def want(what, x, detail=""): ok.append(bool(x)); print("ok  " if x else "BAD ", what, detail)
    W = [world(s) for s in range(4)]; r = [w.mark("cpi", "y2") for w in W]
    want("inflation -> 2-year yield: similar events beat 'nothing happens'", all(x["similar"]["gain"][1] > 0 for x in r), [x["similar"]["gain"] for x in r])
    want("  direction is right", all(x["similar"]["direction"] > .75 for x in r), [x["similar"]["direction"] for x in r]); want("  regression too", all(x["regression"]["gain"][1] > 0 for x in r), [x["regression"]["gain"] for x in r])
    want("  ranges hold about 80%", all(.68 <= x["similar"]["inside"] <= .92 for x in r), [x["similar"]["inside"] for x in r])
    r = [w.mark("jobs", "y2") for w in W]; want("jobs -> 2-year yield: larger swings are seen", np.mean([x["average"]["gain"][0] for x in r]) > 0, [x["average"]["gain"] for x in r])
    f = n = 0
    for w in W + [world(s, effect=False) for s in range(10, 16)]:
        for e in [e for e in w.events if e["kind"] == "cpi" and e["day"] > "2012"][::6]:
            v = w.verdict(e, "wti"); n += 1; f += v["say"] in ("up", "down")
    want("inflation -> oil, where nothing is there: false alarms at most 8%", f / n <= .08, f"{f} of {n}")
    w = W[0]; e = w.events[200]; a = w.estimate(e, "y2"); v = w.verdict(e, "y2"); cut = I.Market({s: [(d, x) for d, x in zip(w.days[s], w.val[s]) if d < e["day"]] for s in w.days}, [dict(p) for p in w.events if p["day"] <= e["day"]], w.moves); e2 = [p for p in cut.events if p["day"] == e["day"]][0]
    want("the answer is the same when the future is removed", a == cut.estimate(e2, "y2") and v == cut.verdict(e2, "y2") and w.sheet(e["day"]) == cut.sheet(e["day"]))
    want("few cases: no estimate", w.verdict(w.events[4], "y2")["say"] == "not enough similar events")
    big = [w.unusual("y2", e["day"])["larger_than"] for e in w.events if e["kind"] == "cpi" and e["day"] > "2010" and abs(e["surprise"]) >= .3]; big = [x for x in big if x is not None]; want("a big surprise day stands out from quiet days", np.mean(big) > .85, round(float(np.mean(big)), 2))
    return all(ok)


def pages():
    """small copies of the publishers' pages for 2000 to today"""
    g = np.random.default_rng(5); today = dt.date.today(); n = lambda d: d.weekday() < 5; days = [dt.date(2000, 1, 3) + dt.timedelta(i) for i in range((today - dt.date(2000, 1, 3)).days)]; days = [d for d in days if n(d)]
    def wed(y, m, d):
        x = dt.date(y, int(m), d); return f"{x + dt.timedelta((2 - x.weekday()) % 7):%Y%m%d}"          # meetings end on a Wednesday
    def get(u, tries=1, **k):
        if "daily-treasury-rates" in u:
            y = int(u.split(".csv/")[1][:4]); return ("Date,\"1 Mo\",\"3 Mo\",\"2 Yr\",\"5 Yr\",\"10 Yr\",\"30 Yr\"\n" + "\n".join(f"{d:%m/%d/%Y},1.0,1.10,1.20,1.30,{'0.52' if d == dt.date(2020, 8, 4) else '1.40'},1.60" for d in reversed(days) if d.year == y)).encode()
        if "/h10/" in u: return ("<table>" + "".join(f"<tr><th id='r{i}'> {d.day}-{d:%b}-{d:%y} </th><td headers='a'>{'ND' if i % 50 == 0 else '1.0155'}</td></tr>".replace(f"{d:%b}", f"{d:%b}".upper()) for i, d in enumerate(days)) + "</table>").encode()
        if "eia.gov" in u:
            if "RBRTE" in u: raise RuntimeError("HTTP Error 503")
            w = [d for d in days if d.weekday() == 0]; return ("<table>" + "".join(f"<tr><td class='B6'>&nbsp;&nbsp;{d.year} {d:%b}-{d.day:2d} to {d + dt.timedelta(4):%b}-{(d + dt.timedelta(4)).day:2d}</td>" + "".join(f"<td class='B3'>{x}</td>" for x in ("61.10", "61.20", "", "-36.98", "60.00")) + "</tr>" for d in w) + "</table>").encode()
        if "openmarket_archive" in u: return b"<h4>2001</h4><table><tr><th>Date</th><th>Increase</th><th>Decrease</th><th>Level (%)</th></tr><tr><td>December 11</td><td>...</td><td>25</td><td>1.75</td></tr></table>"
        if "openmarket.htm" in u: return "<h4>2022</h4><table><tr><th>June 16</th><td>75</td><td>0</td><td>1.50-1.75</td></tr></table><h4>2020</h4><table><tr><td>March 16</td><td>0</td><td>100</td><td>0-0.25</td></tr></table>".encode()
        if "fomccalendars" in u: return "".join(f"<a href='/newsevents/pressreleases/monetary{wed(y, m, 15) if (y, m) != (2022, '06') else '20220615'}a.htm'>HTML</a>" for y in range(today.year - 5, today.year) for m in ("01", "03", "05", "06", "07", "09", "11", "12")).encode()
        if "fomchistorical" in u: y = int(re.search(r"historical(\d{4})", u)[1]); return "".join(f"<a href='/newsevents/pressreleases/monetary{wed(y, m, 20)}a.htm'>Statement</a>" for m in ("01", "03", "05", "06", "08", "09", "10", "12")).encode()
        if "bls.gov" in u:
            c = u.rsplit("/", 1)[1][:-4]; out = []
            for y in range(2000, today.year + 1):
                for m in range(1, 13):
                    d = dt.date(y + m // 12, m % 12 + 1, 13)
                    if d < today: out.append(f"<li>{ENG[m - 1]} {y} Release (<a href='/news.release/{'archives' if d.year > 2008 else 'history'}/{c}_{d:%m%d%Y}.{'htm' if d.year > 2008 else 'txt'}'>HTML</a>) (<a href='/news.release/archives/{c}_{d:%m%d%Y}.pdf'>PDF</a>)</li>")
            return "".join(reversed(out)).encode()
        raise RuntimeError("unknown page " + u)
    def post(u, body):
        def val(s, y, m):
            i = (y - 1999) * 12 + m
            if s.startswith("CUUR"): return {(2021, 6): 271.696, (2022, 6): 296.311}.get((y, m), 100 * 1.02 ** (i / 12))
            return 130000 + 150 * i if s.startswith("CES") else 5.0
        return json.dumps({"status": "REQUEST_SUCCEEDED", "Results": {"series": [{"seriesID": s, "data": [{"year": str(y), "period": f"M{m:02d}", "value": "-" if (y, m) == (2025, 10) else str(val(s, y, m))} for y in range(int(body["startyear"]), int(body["endyear"]) + 1) for m in range(1, 13) if dt.date(y, m, 1) < today]} for s in body["seriesid"]]}}).encode()
    return get, post


def test_collector():
    get, post = pages(); d = tempfile.mkdtemp(); rec = dict(D.RECIPES["markets"]); D.RECIPES["markets"] = {**rec, "run": lambda b: M.collect_markets(b, get, post, pause=0)}
    try: card = D.collect(d, "markets")
    finally: D.RECIPES["markets"] = rec
    print({t["name"]: t["rows"] for t in card["tables"]}, len(card["checks"]), "checks |", card["notes"]); m = I.load(d); q = lambda s: D.query(d, "markets", s)["rows"]
    print(q("select * from events where day between '2022-06-10' and '2022-07-14'")); print(q("select * from events where day like '2020-03%'")); print(q("select kind, count(*), min(day), max(day) from events group by kind"))
    assert "Brent" in card["notes"] and "brent" not in m.days; assert q("select value from prices where series='wti' and day='2020-04-20'")
    v = m.verdict([e for e in m.events if e["kind"] == "cpi"][-1], "y10"); print(v["say"], v["n"], m.sheet("2024-05-01")); assert m.move("wti", m.at("wti", "2020-04-23")) is None
    f = lambda y, ch, target: I.Market({"y3m": [("2024-01-02", y)]}, [{"day": "2024-01-31", "kind": "fed", "value": ch, "target": target}], {"y3m": "bp"}).events[0]["surprise"]
    assert f(5.375, 0.0, 5.5) == 0 and f(5.125, -25.0, 5.25) == 0 and f(5.375, -25.0, 5.25) == -25      # expected; expected cut; cut out of the blue
    assert v["say"] == "no clear direction"
    return True


if __name__ == "__main__":
    t = time.time(); a = test_collector(); b = test_tools(); print("ALL OK" if a and b else "FAILED", f"{time.time() - t:.0f} s"); sys.exit(0 if a and b else 1)
