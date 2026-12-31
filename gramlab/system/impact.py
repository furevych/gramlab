"""What happened to markets around an announcement, and what similar ones did before. The usual methods, kept as the yardstick for
any later method (docs/MARKETS.md).

Rules that hold everywhere here: for an event on day t only what was known before t is used; a move is measured from the last value
before the event; an estimate with too few similar events is not given.
"""
import bisect, math, sqlite3
import numpy as np

NOON = {"eur", "gbp", "jpy", "cny", "dollar"}      # the Fed's exchange rates are taken at noon in New York, its decisions come at 2 p.m.: the move is noon to noon of the next day
LEAST = 12                       # similar past events needed for an estimate
FEATURES = ["surprise", "value", "slope", "vol", "trend", "target_gap"]


class Market:
    def __init__(self, prices, events, moves):
        """prices {series: [(day, value)]}, events [dict(day, kind, about, value, previous)], moves {series: 'bp' | 'pct'}"""
        self.moves = moves; self.days, self.val = {}, {}
        for s, v in prices.items():
            v = sorted(v); self.days[s] = [d for d, _ in v]; self.val[s] = np.array([x for _, x in v], float)
        self.events = sorted(events, key=lambda e: (e["day"], e["kind"])); self.event_days = sorted({e["day"] for e in self.events})
        for e in self.events:
            e["surprise"] = self.surprise(e)

    # ---- moves
    def at(self, s, day):
        """position of the first market day on or after the event (a Sunday announcement counts on Monday)"""
        i = bisect.bisect_left(self.days[s], day)
        return i if i < len(self.days[s]) else None

    def spot(self, e, s):
        """position of the first value that can hold the event"""
        i = self.at(s, e["day"])
        return i if i is None or e["kind"] != "fed" or s not in NOON or self.days[s][i] != e["day"] else i + 1

    def move(self, s, i, k=1):
        """move from the last value before day i to the end of its k-th day; None at the edges or over a hole in the data"""
        v = self.val[s]
        if i is None or i < 1 or i + k - 1 >= len(v):
            return None
        a, b = v[i - 1], v[i + k - 1]
        if self.moves[s] == "bp":
            return float((b - a) * 100)
        return float(100 * math.log(b / a)) if a > 0 and b > 0 else None      # oil below zero in April 2020 has no percentage

    def daily(self, s, i, n):
        """the n daily moves before day i"""
        return np.array([m for m in (self.move(s, j) for j in range(max(1, i - n), i)) if m is not None])

    # ---- before the event
    def last(self, s, day, back=0):
        if s not in self.days:
            return None
        i = bisect.bisect_left(self.days[s], day) - 1 - back
        return float(self.val[s][i]) if i >= 0 else None

    def surprise(self, e):
        """What was not expected, as far as free data can tell. Inflation, jobs, unemployment: value minus the month before (no forecasts are free).
        Fed: change minus what the 3-month yield had already moved away from the target."""
        if e.get("value") is None:
            return None
        if e["kind"] == "fed":
            y, old = self.last("y3m", e["day"]), None if e.get("target") is None else e["target"] - e["value"] / 100
            return None if y is None or old is None else round(e["value"] - max(-75, min(75, 100 * (y - (old - .125)))), 1)
        return None if e.get("previous") is None else round(e["value"] - e["previous"], 3)

    def sheet(self, day):
        """indicators as they stood on the eve of the day"""
        L = lambda s, b=0: self.last(s, day, b); ch = lambda s, b: None if L(s) is None or L(s, b) is None else (L(s) - L(s, b)) * 100 if self.moves[s] == "bp" else 100 * (L(s) / L(s, b) - 1) if min(L(s), L(s, b)) > 0 else None
        out = {"10-year yield, %": L("y10"), "10-year minus 2-year, points": None if L("y10") is None or L("y2") is None else round(L("y10") - L("y2"), 2),
               "10-year yield, change in 3 months, bp": ch("y10", 63), "dollar, 3 months, %": ch("dollar", 63), "oil, 3 months, %": ch("wti", 63)}
        for s, name in (("y10", "usual daily move of the 10-year, bp"), ("wti", "usual daily move of oil, %")):
            if s in self.days:
                m = self.daily(s, bisect.bisect_left(self.days[s], day), 20); out[name] = float(m.std()) if len(m) > 9 else None
        for k, name in (("cpi", "last published inflation, %"), ("unemployment", "last published unemployment, %")):
            p = [e["value"] for e in self.events if e["kind"] == k and e["day"] < day]; out[name] = p[-1] if p else None
        return {k: None if v is None else round(v, 2) for k, v in out.items()}

    def features(self, e, s):
        i = bisect.bisect_left(self.days[s], e["day"]); m = self.daily(s, i, 20); q = self.daily(s, i, 63)
        sl = (self.last("y10", e["day"]), self.last("y2", e["day"])); y = self.last("y3m", e["day"])
        return [e.get("surprise"), e.get("value"), None if None in sl else sl[0] - sl[1], float(m.std()) if len(m) > 9 else None, float(q.sum()) if len(q) > 30 else None, None if y is None or e.get("target") is None else e["target"] - y]

    # ---- was the day unusual?
    def quiet(self, s, day, k=1, span=250):
        """moves over the same number of days, up to a year before, that hold no known announcement and had similar daily swings"""
        i = bisect.bisect_left(self.days[s], day)               # also for news of today, when there is no price of today yet
        now = self.daily(s, i, 20); sd = now.std() if len(now) > 9 else None; busy = set()
        for d in self.event_days[bisect.bisect_left(self.event_days, self.days[s][max(0, i - span - 5)]):bisect.bisect_right(self.event_days, day)]:
            j = self.at(s, d)
            if j is not None:
                busy.add(j)
        out = []
        for j in range(max(21, i - span), i - k + 1):
            if any(x in busy for x in range(j, j + k)):
                continue
            m = self.move(s, j, k); z = self.daily(s, j, 20).std() if sd else 0
            if m is not None and (not sd or sd / 2 <= z <= 2 * sd):
                out.append(m)
        return np.array(out)

    def unusual(self, s, day, k=1):
        """{move, share of quiet days with a smaller move, quiet days used}"""
        m = self.move(s, self.at(s, day), k); q = self.quiet(s, day, k)
        return {"move": m, "quiet_days": len(q), "larger_than": None if m is None or len(q) < 40 else float(np.mean(np.abs(q) < abs(m)))}

    # ---- what similar events did
    def past(self, e, s, k=1):
        """[(event, move)] of the same kind whose window had closed before this event"""
        i0 = bisect.bisect_left(self.days[s], e["day"]); out = []
        for p in self.events:
            if p["day"] >= e["day"]:
                break
            if p["kind"] == e["kind"]:
                i = self.spot(p, s); m = self.move(s, i, k)
                if m is not None and i + k - 1 < i0:
                    out.append((p, m))
        return out

    def similar(self, e, s, k=1, n=25):
        """past events of the kind, nearest first: distance over what was known before each event, in units of its usual spread"""
        P = self.past(e, s, k)
        if not P:
            return []
        X = np.array([[np.nan if v is None else v for v in self.features(p, s)] for p, _ in P], float); x = np.array([np.nan if v is None else v for v in self.features(e, s)], float)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); sd = np.nanstd(X, 0)
            sd[~(sd > 0)] = np.nan; w = np.array([2.0, 1, .5, .5, .5, .5]); D = ((X - x) / sd) ** 2 * w; have = ~np.isnan(D); dist = np.sqrt(np.nansum(D, 1) / np.maximum((have * w).sum(1), .5))
        return [(P[j][0], P[j][1], float(dist[j])) for j in np.argsort(dist, kind="stable")[:n]]

    # ---- the usual estimates; every one answers (middle, low, high) or None
    def estimate(self, e, s, k=1, method="similar"):
        if method == "none":                                       # nothing happens: the spread of quiet days
            q = self.quiet(s, e["day"], k); return (0.0, *np.percentile(q, [10, 90])) if len(q) >= 40 else None
        P = self.past(e, s, k)
        if len(P) < LEAST:
            return None
        if method == "average":
            m = np.array([x for _, x in P]); return (float(np.median(m)), *np.percentile(m, [10, 90]))
        if method == "similar":
            m = np.array([x for _, x, _ in self.similar(e, s, k)])
            return (float(np.median(m)), *np.percentile(m, [10, 90])) if len(m) >= LEAST else None
        if method == "regression":                                 # ridge on the same features, missing values as the average
            X = np.array([[np.nan if v is None else v for v in self.features(p, s)] for p, _ in P], float); x = np.array([np.nan if v is None else v for v in self.features(e, s)], float); y = np.array([m for _, m in P])
            ok = np.isfinite(X).sum(0) > len(P) / 2; X, x = X[:, ok], x[ok]; mu = np.nanmean(X, 0); sd = np.nanstd(X, 0); sd[sd == 0] = 1
            Z = np.nan_to_num((X - mu) / sd); z = np.clip(np.nan_to_num((x - mu) / sd), -4, 4); lo, hi = np.percentile(y, [2, 98]); c = np.clip(y, lo, hi)
            b = np.linalg.solve(Z.T @ Z + 5 * np.eye(Z.shape[1]), Z.T @ (c - c.mean())); f = float(c.mean() + z @ b); r = y - (c.mean() + Z @ b); return (f, *(f + np.percentile(r, [10, 90])))
        raise ValueError(method)

    def verdict(self, e, s, k=1):
        """for a person: direction, range, how often, the nearest cases; or why nothing is said"""
        S = self.similar(e, s, k); m = np.array([x for _, x, _ in S]); q = self.quiet(s, e["day"], k)
        if len(m) < LEAST:
            return {"series": s, "say": "not enough similar events", "n": len(m)}
        up = float(np.mean(m > 0) + np.mean(m == 0) / 2); n = len(m)   # a day without a move speaks for neither side
        z = abs(up - .5) * 2 * math.sqrt(n); size = float(np.median(np.abs(m)) / np.median(np.abs(q))) if len(q) >= 40 and np.median(np.abs(q)) > 0 else None
        say = "up" if z >= 2 and up > .5 else "down" if z >= 2 else "no clear direction"
        return {"series": s, "say": say, "n": n, "share_up": round(up, 2), "middle": round(float(np.median(m)), 2), "range": [round(float(x), 2) for x in np.percentile(m, [10, 90])], "size_against_quiet_days": None if size is None else round(size, 1),
                "nearest": [{"day": p["day"], "about": p.get("about"), "value": p["value"], "surprise": p["surprise"], "move": round(x, 2)} for p, x, _ in S[:5]]}

    # ---- how large the next move will be: this can be told in advance, its direction hardly (RESULTS.md, 2026-12-31)
    def _sizes(self, s):
        """for every day: how much the market moved lately (1, 5, 22, 63 days: Corsi's HAR, 2009), what is announced on the next day, and how large that day's move was"""
        d, v = self.days[s], self.val[s]; r = np.full(len(v), np.nan)
        with np.errstate(all="ignore"): r[1:] = np.diff(v) * 100 if self.moves[s] == "bp" else 100 * np.diff(np.log(np.where(v > 0, v, np.nan)))
        a = np.abs(r); ok = np.isfinite(a); c, k = np.cumsum(np.where(ok, a, 0)), np.cumsum(ok); floor = .05 * np.nanmedian(a); on = {q: {e["day"] for e in self.events if e["kind"] == q} for q in ("fed", "cpi", "jobs")}
        def lately(n): b = np.r_[np.zeros(n), c[:-n]]; m = np.r_[np.zeros(n), k[:-n]]; return np.log((c - b) / np.maximum(k - m, 1) + floor)
        X = np.column_stack([np.ones(len(v))] + [lately(n) for n in (1, 5, 22, 63)]); return X, a, on

    def size(self, s, day, kinds=(), often=.8):
        """the size the move of this day will stay under in `often` of the cases; kinds: what is announced that day. Only days before it are used."""
        if not hasattr(self, "_kept"): self._kept = {}
        X, a, on = self._kept[s] if s in self._kept else self._kept.setdefault(s, self._sizes(s)); d = self.days[s]; i = bisect.bisect_left(d, day) - 1
        if i < 500: return None
        t = np.arange(130, i); flag = lambda q: np.array([float(d[j + 1] in on[q]) for j in t]); C = np.column_stack([X[t]] + [flag(q) for q in ("fed", "cpi", "jobs")] + [np.array([float(d[j] in on["fed"]) for j in t])]); y = a[t + 1]; ok = np.isfinite(y); C, y = C[ok], y[ok]
        lift = .1 * np.median(y); Y = np.log(y + lift); w = np.linalg.solve(C.T @ C + 1e-6 * np.eye(C.shape[1]), C.T @ Y); rest = Y - C @ w; x = np.r_[X[i], [float(q in kinds) for q in ("fed", "cpi", "jobs")], float(d[i] in on["fed"])]
        f = lambda p: max(0.0, float(np.exp(x @ w + np.quantile(rest, p)) - lift)); usual = float(np.quantile(y[-250:], often)); return {"series": s, "under": round(f(often), 2), "half_under": round(f(.5), 2), "usual_day": round(usual, 2), "against_usual": round(f(often) / usual, 2) if usual else None, "last_price_day": d[i]}

    # ---- marking: later events only
    def mark(self, kind, s, k=1, since="2012-01-01", methods=("none", "average", "similar", "regression"), own=None):
        """Every method answers the same events, each from its past alone. error: mean miss of the middle; loss: the 80% range (pinball; smaller is better);
        inside: share of moves inside the range (should be near .8); direction: right side when the middle is at least a fifth of a usual move."""
        E = [e for e in self.events if e["kind"] == kind and e["day"] >= since]; est = {m: (lambda e, m=m: self.estimate(e, s, k, m)) for m in methods}; est.update(own or {}); R = {m: [] for m in est}
        for e in E:
            y = self.move(s, self.spot(e, s), k); a = {m: f(e) for m, f in est.items()} if y is not None else {}
            if a and all(a.values()):
                q = np.median(np.abs(self.quiet(s, e["day"], k)))
                for m, (c, lo, hi) in a.items():
                    pin = lambda t, p: max(p * (y - t), (p - 1) * (y - t)); R[m].append((abs(y - c), pin(lo, .1) + pin(hi, .9) + pin(c, .5), lo <= y <= hi, None if abs(c) < q / 5 else (y > 0) == (c > 0)))
        out = {}
        for m, r in R.items():
            d = [x[3] for x in r if x[3] is not None]; out[m] = {"events": len(r), "error": round(float(np.mean([x[0] for x in r])), 3), "loss": round(float(np.mean([x[1] for x in r])), 3), "inside": round(float(np.mean([x[2] for x in r])), 2), "direction": round(float(np.mean(d)), 2) if len(d) >= 10 else None, "said_direction": len(d)} if r else {"events": 0}
        if "none" in R and R["none"]:                               # better than 'nothing happens'? the difference per event, with its uncertainty
            z = np.array([x[1] for x in R["none"]]); g = np.random.default_rng(1); ix = g.integers(0, len(z), (2000, len(z)))
            for m, r in R.items():
                if m != "none":
                    d = z - np.array([x[1] for x in r]); b = d[ix].mean(1); out[m]["gain"] = [round(float(x), 3) for x in (d.mean(), *np.percentile(b, [2.5, 97.5]))]
        return out


def load(d, name="markets"):
    from .datasets import root
    c = sqlite3.connect(f"file:{(root(d) / name / (name + '.sqlite')).as_posix()}?mode=ro", uri=True)
    try:
        P = {}
        for day, s, v in c.execute("select day, series, value from prices order by day"):
            P.setdefault(s, []).append((day, v))
        E = [dict(zip(("day", "kind", "about", "value", "previous", "target"), r)) for r in c.execute("select day, kind, about, value, previous, target from events")]
        return Market(P, E, dict(c.execute("select series, move from series")))
    finally:
        c.close()
