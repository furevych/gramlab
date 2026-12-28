"""Relations in a table of people: which factors go together with an outcome, which of these links survive, and which
of them could apply to one given case. numpy + scipy only, so the same file runs on Kaggle.

A link between X and Y is never taken as it looks. It is asked, in this order:
  1. is it there in one group of people AND in other people who were not used to find it?
  2. does it stay after age and sex?  3. does it stay after everything that comes earlier than X?
  4. does it pass through something later (sitting -> weight -> pressure), so that the later factor may be the real one?
     Could Y itself be the reason for X (a medicine is given because of high pressure)?
  5. is it a straight line or a curve (too little and too much)?  6. is it the same for women and men, young and old?
  7. how strong would an unknown factor have to be to explain it away?
The answer is a verdict in words with the numbers behind it. Data of this kind show links, not proof of cause.

"Place" is the order of events: 0 given at birth, 1 background, 2 habits, 3 body, 4 conditions, 5 treatment, 6 measured
today. Only columns of an earlier or the same place are used to correct a link; later ones may be its result.
"""
import csv, io, json, math, re, sqlite3, time
from pathlib import Path
import numpy as np
from scipy import stats

SHRINK = 0.6                      # a link that loses more than this share after correction counts as explained
TWIN = 0.75                       # two columns of the same place this similar are one thing measured twice
TRUST = {"instrument": 1.0, "laboratory": 1.0, "record": 1.0, "doctor": 0.7, "patient": 0.5}       # ASSUMPTION: how far a source is trusted in the score
PLACES = ["given at birth", "background", "habits", "body", "conditions", "treatment", "measured today"]


class Table:
    """Columns as numbers, with what is known about them."""
    def __init__(self, cols, meta=None, w=None, strata=None, cluster=None, rounds=None, notes=()):
        self.c = {k: np.asarray(v, float) for k, v in cols.items()}; self.n = len(next(iter(self.c.values()))); self.meta = {k: {"words": k.replace("_", " "), "unit": "", "told_by": "", "place": None, "because_of": "", "same_as": "", "treated": "", **{a: b for a, b in ((meta or {}).get(k) or {}).items() if b is not None}} for k in self.c}
        self.w = np.ones(self.n) if w is None else np.nan_to_num(np.asarray(w, float)); self.weighted = w is not None
        self.cl = None
        if cluster is not None:
            _, self.st = np.unique(np.asarray(strata) if strata is not None else np.zeros(self.n), return_inverse=True); _, self.cl = np.unique(self.st * 1_000_003 + np.unique(np.asarray(cluster), return_inverse=True)[1], return_inverse=True)
        self.rounds = None if rounds is None else np.asarray(rounds); self.notes = list(notes); self._z = {}

    def words(self, k): return self.meta[k]["words"]
    def place(self, k): return self.meta[k]["place"]
    def binary(self, k): return set(np.unique(self.c[k][~np.isnan(self.c[k])])) <= {0.0, 1.0}

    def scale(self, k):
        """(values ready for a model, centre, spread, on a log scale?) - extreme 0.5% on each side are pulled in."""
        if k not in self._z:
            v = self.c[k]; ok = ~np.isnan(v); log = False
            if self.binary(k):
                self._z[k] = (v, 0.0, 1.0, False, (0.0, 1.0))
            else:
                x = v[ok]; lo, hi = np.quantile(x, [.005, .995]); log = bool(x.min() > 0 and stats.skew(np.clip(x, lo, hi)) > 1.5 and hi / max(lo, 1e-9) > 5); f = np.log if log else (lambda a: a)
                x = f(np.clip(v, lo, hi)); m, s = np.nanmean(x), np.nanstd(x) or 1.0; self._z[k] = ((x - m) / s, m, s, log, (float(lo), float(hi)))
        return self._z[k]


# ------------------------------------------------------------------ reading data
def from_dataset(d, name="health-survey"):
    f = Path(d) / "datasets" / name / f"{name}.sqlite"
    if not f.exists():
        raise ValueError(f"the dataset {name} is not collected yet (Data tab)")
    c = sqlite3.connect(f"file:{f.as_posix()}?mode=ro", uri=True); c.row_factory = sqlite3.Row
    try:
        meta = {r["name"]: dict(r) for r in c.execute("select * from columns")}; rows = c.execute("select * from people").fetchall()
    finally:
        c.close()
    keys = rows[0].keys(); A = {k: [r[k] for r in rows] for k in keys}; num = lambda k: np.array([np.nan if v is None else v for v in A[k]], float); cols = {k: num(k) for k in meta if k in A}
    cols = {k: v for k, v in cols.items() if (~np.isnan(v)).sum() >= 200}; w = num("weight_exam")
    return Table(cols, meta, w, num("stratum"), num("cluster"), A["round"], ["US adults 20+, weighted to the population"])


GUESS = [(0, r"^(age\w*|sex|gender|female|male|race|ethnic\w*|birth\w*)$|age_?(years|group)"), (1, r"educat|income|school|occupation|marital|insur"), (2, r"smok|alcohol|drink|sleep|exercise|activity|diet"), (3, r"\bbmi\b|weight|waist|height|body"),
         (5, r"medic|drug|therap|treat|dose|surgery"), (4, r"history|diagnos|disease|comorbid|condition|stage|depress|anxiety")]


def from_csv(text, limit=300_000, name="file"):
    """Any table with a header. Text columns with few values become yes/no columns; identifiers are left out."""
    rd = csv.reader(io.StringIO(text), delimiter=";" if text[:4000].count(";") > text[:4000].count(",") else ","); head = [h.strip().lstrip("\ufeff") or f"column {i+1}" for i, h in enumerate(next(rd))]; rows = [r for _, r in zip(range(limit), rd) if any(x.strip() for x in r)]
    if len(rows) < 50:
        raise ValueError("a table needs at least 50 rows")
    cols, meta, notes = {}, {}, []; blank = {"", "na", "n/a", "nan", "null", "none", ".", "?"}
    for j, h in enumerate(head):
        v = [(r[j].strip() if j < len(r) else "") for r in rows]; full = [x for x in v if x.lower() not in blank]; kinds = set(full); lowered = {x.lower() for x in kinds}
        if len(full) < 40 or len(kinds) < 2:
            notes.append(f"{h}: left out (almost empty or always the same)"); continue
        place = next((p for p, pat in GUESS if re.search(pat, h.lower().replace("-", "_"))), None)
        try:
            x = np.array([np.nan if a.lower() in blank else float(a.replace(",", "")) for a in v]); isnum = True
        except ValueError:
            isnum = False
        if (len(kinds) == len(full) and (not isnum or np.nanmin(np.diff(np.sort(x[~np.isnan(x)]))) == 1 or re.search(r"(^|_)(id|index|key|no)$", h.lower()))) or re.search(r"(^|_)(id|uuid)$", h.lower()):
            notes.append(f"{h}: left out (an identifier)"); continue
        if isnum:
            if len(kinds) == 2 and set(np.unique(x[~np.isnan(x)])) != {0.0, 1.0}:
                a, b = np.unique(x[~np.isnan(x)]); x = np.where(np.isnan(x), np.nan, (x == b) * 1.0); cols[f"{h} = {b:g}"] = x; meta[f"{h} = {b:g}"] = {"unit": "yes/no", "place": place, "of": h}
            else:
                cols[h] = x; meta[h] = {"place": place, "of": h}
        elif lowered <= {"yes", "no"} or lowered <= {"true", "false"} or lowered <= {"y", "n"}:
            cols[h] = np.array([np.nan if a.lower() in blank else float(a.lower() in ("yes", "true", "y")) for a in v]); meta[h] = {"unit": "yes/no", "place": place, "of": h}
        elif len(kinds) <= 12:
            order = sorted(kinds, key=lambda k: -full.count(k))
            for k in order[0 if len(kinds) > 2 else 1:]:
                if 25 <= full.count(k):
                    cols[f"{h} = {k}"] = np.array([np.nan if a.lower() in blank else float(a == k) for a in v]); meta[f"{h} = {k}"] = {"unit": "yes/no", "place": place, "of": h}
        else:
            notes.append(f"{h}: left out (free text or too many different values)")
    if len(cols) < 2:
        raise ValueError("fewer than two usable columns")
    return Table(cols, meta, notes=notes)


# ------------------------------------------------------------------ one careful regression
def fit(T, y, X, keep):
    """Weighted least squares; uncertainty from the survey's own clusters (or row by row). First column of X is the one asked about.
    -> effect, standard error, degrees of freedom, share of the remaining differences it explains"""
    w = T.w[keep]; Z = np.column_stack([X[keep], np.ones(keep.sum())]); yy = y[keep]; s = np.sqrt((Z ** 2).mean(0)); s[s < 1e-12] = 1; Z = Z / s; sw = np.sqrt(w); A = Z * sw[:, None]; G = A.T @ A; G[np.diag_indices_from(G)] += 1e-9 * np.trace(G) / len(G)
    inv = np.linalg.inv(G); b = inv @ (A.T @ (yy * sw)); e = yy - Z @ b; U = Z * (w * e)[:, None]; n, k = Z.shape
    if T.cl is not None:
        c, st = np.unique(T.cl[keep], return_inverse=True)[1], T.st[keep]; m = c.max() + 1; S = np.zeros((m, k)); np.add.at(S, c, U); h = np.zeros(m, int); h[c] = st; M = np.zeros((k, k)); df = 0
        for q in np.unique(h):
            R = S[h == q]; r = len(R)
            if r > 1:
                D = R - R.mean(0); M += r / (r - 1) * D.T @ D; df += r - 1
        df = max(df, 1)
    else:
        M = U.T @ U * n / max(n - k, 1); df = max(n - k, 1)
    V = inv @ M @ inv; beta = b[0] / s[0]; se = math.sqrt(max(V[0, 0], 1e-30)) / s[0]; r = Z[:, 0] - Z[:, 1:] @ np.linalg.lstsq(A[:, 1:], A[:, 0], rcond=None)[0]; ss = (w * e * e).sum(); part = b[0] ** 2 * (w * r * r).sum()
    return beta, se, df, part / max(part + ss, 1e-30)


def plain(v):
    """numpy numbers -> ordinary ones, so that a result can be saved as JSON."""
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    v = v.item() if isinstance(v, np.generic) else v; return None if isinstance(v, float) and not math.isfinite(v) else v


def pval(b, se, df): return float(2 * stats.t.sf(abs(b) / se, df))


def block(T, names, keep):
    """Columns to correct for: value and its square, missing answers set to the average and marked."""
    out = []
    for k in names:
        z = T.scale(k)[0]; miss = np.isnan(z); m = np.average(z[keep & ~miss], weights=np.maximum(T.w[keep & ~miss], 1e-9)) if (keep & ~miss).any() else 0.0; x = np.where(miss, m, z); out.append(x)
        if not T.binary(k):
            out.append(x ** 2)
        if miss[keep].mean() > 0.01:
            out.append(miss * 1.0)
    born = [k for k in names if T.place(k) == 0]
    if len(born) == 2:                                            # age works differently in women and men
        a, b = (np.nan_to_num(T.scale(k)[0]) for k in born); out.append(a * b)
    return np.column_stack(out) if out else np.zeros((T.n, 0))


def rank_corr(T, a, b):
    x, y = T.c[a], T.c[b]; ok = ~np.isnan(x) & ~np.isnan(y)
    if ok.sum() < 50:
        return 0.0
    r = stats.spearmanr(x[ok], y[ok]).statistic; return 0.0 if np.isnan(r) else float(r)


def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum.accumulate((p[o] * len(p) / (np.arange(len(p)) + 1))[::-1])[::-1]; return np.minimum(q, 1)


class Relations:
    def __init__(self, T, outcome, factors=None, known=None, say=lambda m: None):
        if outcome not in T.c:
            raise ValueError(f"no column called {outcome}")
        self.known, self.say, self.treated = known or (lambda x, y: None), say, None; how = re.fullmatch(r"(\w+) ([+/]) ([\d.]+)", str(T.meta[outcome]["treated"]))
        if how and how[1] in T.c:                                 # the outcome as it would be without its medicine
            A = Table.__new__(Table); A.__dict__.update(T.__dict__); A.c, A._z = dict(T.c), {k: v for k, v in T._z.items() if k != outcome}; on, k = T.c[how[1]] == 1, float(how[3]); A.c[outcome] = np.where(on, T.c[outcome] + k if how[2] == "+" else T.c[outcome] / k, T.c[outcome]); self.treated = (how[1], how[2], k); self.plainY = T.c[outcome]; T = A
        self.T, self.y = T, outcome; z, m, s, self.log, _ = T.scale(outcome); self.Y = z if T.binary(outcome) else z * s; self.bin = T.binary(outcome); self.unit = "percentage points" if self.bin else "%" if self.log else (T.meta[outcome]["unit"] or "units"); self.mult = 100.0 if self.bin else 1.0
        self.because = {k for k in T.c if k != outcome and (T.meta[k]["because_of"] == "*" or outcome in str(T.meta[k]["because_of"]).split())}; of = T.meta[outcome].get("of", outcome)
        self.corr = {k: rank_corr(T, k, outcome) for k in T.c if k != outcome}; self.same = {k for k, r in self.corr.items() if abs(r) > 0.9 or T.meta[k].get("of", k) == of or outcome in str(T.meta[k]["same_as"]).split()}
        self.all = [k for k in T.c if k != outcome and k not in self.same]; self.factors = [k for k in (factors or self.all) if k in self.all]; self.ok = ~np.isnan(self.Y) & (T.w > 0); self._tw = {}
        py = T.place(outcome); self.late = {k for k in self.all if py is not None and T.place(k) is not None and T.place(k) > py}

    def say_effect(self, b): return b * self.mult if not self.log else 100 * (math.exp(b) - 1)

    def twins(self, x):
        """The same thing measured twice (waist, body mass index). Similar columns of a DIFFERENT place stay in the comparison: a dose that
        follows how ill people are is similar to illness, and leaving illness out would blame the dose."""
        if x not in self._tw:
            self._tw[x] = {k for k in self.all if k != x and ((self.T.place(k) == self.T.place(x) and abs(rank_corr(self.T, k, x)) > TWIN) or self.T.meta[k].get("of", k) == self.T.meta[x].get("of", x))}
        return self._tw[x]

    def earlier(self, x):
        """What a fair comparison corrects for: earlier or same place, not a twin of x, not something caused by the outcome."""
        px = self.T.place(x); fine = lambda k: k != x and k not in self.because and k not in self.late and k not in self.twins(x); P = self.T.place
        if px is None:
            return [k for k in self.all if fine(k)]
        # a column whose order is unknown is used too (safer: a medicine looks harmful when the ill get more of it), except for things given at birth
        return [k for k in self.all if fine(k) and ((P(k) is not None and P(k) <= px) or (P(k) is None and px > 0))]

    def later(self, x):
        """Body and conditions that come after x and before the outcome: the link may pass through them."""
        px, py = self.T.place(x), self.T.place(self.y); return [] if px is None else [k for k in self.all if self.T.place(k) is not None and px < self.T.place(k) < min(5, py if py is not None else 5) and k not in self.because and k not in self.late and k not in self.twins(x)]

    def born(self, x): return [k for k in self.all if k != x and self.T.place(k) == 0 and k not in self.twins(x)]

    def effect(self, x, names, rows=None, curve=False, Y=None):
        T = self.T; z = T.scale(x)[0]; keep = self.ok & ~np.isnan(z)
        if rows is not None:
            keep = keep & rows
        if keep.sum() < 100 or (T.binary(x) and min((z[keep] == 1).sum(), (z[keep] == 0).sum()) < 25) or np.nanstd(z[keep]) < 1e-9:
            return None
        C = block(T, names, keep); q = z - (0 if T.binary(x) else np.average(z[keep], weights=T.w[keep])); X = np.column_stack([q ** 2, q, C]) if curve else np.column_stack([q, C])
        b, se, df, part = fit(T, self.Y if Y is None else Y, np.nan_to_num(X), keep); return {"b": b, "se": se, "df": df, "p": pval(b, se, df), "part": part, "n": int(keep.sum())}

    def halves(self):
        """People used to find a link, and other people used to test it."""
        T = self.T
        if T.rounds is not None and len(np.unique(T.rounds)) > 1:
            r = np.unique(T.rounds); return [(T.rounds == r[0], T.rounds == r[-1])]
        out = []
        for s in range(15):
            g = np.random.default_rng(s).random(T.n) < 0.5; out.append((g, ~g))
        return out

    def turning(self, x, names):
        """Where a curve turns, in the column's own unit, and whether that is inside the usual range."""
        T = self.T; z, m, s, log, _ = T.scale(x); keep = self.ok & ~np.isnan(z); mz = np.average(z[keep], weights=T.w[keep]); q = z - mz; C = block(T, names, keep); X = np.nan_to_num(np.column_stack([q ** 2, q, C, np.ones(T.n)]))[keep]; w = np.sqrt(T.w[keep]); b = np.linalg.lstsq(X * w[:, None], self.Y[keep] * w, rcond=None)[0]
        if abs(b[0]) < 1e-12:
            return None, False
        t = -b[1] / (2 * b[0]); lo, hi = np.quantile(q[keep], [.1, .9]); v = (t + mz) * s + m; return float(math.exp(v) if log else v), bool(lo < t < hi)

    def explainers(self, x, base, start, names):
        """Which single column takes the most of the link away, when added to age and sex."""
        rows = []
        for k in names:
            if k in base:
                continue
            e = self.effect(x, base + [k])
            if e and abs(start) > 0:
                rows.append((1 - e["b"] / start, k))
        return [(self.T.words(k), round(float(min(s, 1.5)), 2)) for s, k in sorted(rows, reverse=True)[:3] if s > 0.15]

    def scan(self):
        T = self.T; parts = self.halves(); todo = []; R = {}
        for i, x in enumerate(self.factors):
            self.say(f"{T.words(x)} ({i + 1} of {len(self.factors)})"); born, early = self.born(x), self.earlier(x); raw = self.effect(x, []); base = self.effect(x, born); full = self.effect(x, early)
            if not raw or not base or not full:
                R[x] = {"factor": x, "verdict": "too little data"}; continue
            R[x] = {"factor": x, "raw": raw, "base": base, "full": full, "early": early, "born": born}; todo.append(x)
        # every question (straight or curved, for every factor) is counted when correcting for luck
        ask = [(x, c) for x in todo for c in ((False, True) if not T.binary(x) else (False,))]; P1, P2, S = [], [], []
        for a, b in parts:
            f1 = [self.effect(x, R[x]["early"], a, c) for x, c in ask]; q = bh([e["p"] if e else 1 for e in f1]); f2 = [self.effect(x, R[x]["early"], b, c) if qq < .05 else None for (x, c), qq in zip(ask, q)]
            P1.append(q); P2.append([e["p"] if e and g and np.sign(e["b"]) == np.sign(g["b"]) else 1.0 for e, g in zip(f2, f1)]); S.append([bool(e and g) for e, g in zip(f2, f1)])
        k = len(parts); P2 = np.array(P2).reshape(k, -1); final = P2[0] if k == 1 else np.minimum(1, 2 * np.median(P2, 0)); ok = {a: bool(p < .05) for a, p in zip(ask, final)}; pf = {a: float(p) for a, p in zip(ask, final)}
        for x in todo:
            self.say(f"judging {T.words(x)}"); R[x] = self.judge(R[x], ok[(x, False)], ok.get((x, True), False), min(pf[(x, False)], pf.get((x, True), 1)))
        order = {"holds": 0, "curve": 1, "turns around": 1, "redirected": 2, "needs the assumption": 3, "explained": 2, "explained by age and sex": 2, "runs the other way": 3, "not confirmed": 4, "no link": 5, "too little data": 6}
        for r in R.values():
            for k in ("raw", "base", "full", "early", "born"):
                r.pop(k, None)
        L = sorted(R.values(), key=lambda r: (order.get(r["verdict"], 9), -r.get("score", 0), -r.get("explains", 0)))
        return plain({"outcome": self.y, "words": T.words(self.y), "unit": self.unit, "people": int(self.ok.sum()), "tested": len(ask), "how": "found in one round, tested in the other" if T.rounds is not None else "15 random halves: found in one half, tested in the other", "relations": L, "same_thing": [T.words(k) for k in self.same], "assumption": self.assumption(), "treated_by": self.treated[0] if self.treated else None, "notes": T.notes, "when": time.strftime("%Y-%m-%d %H:%M")})

    def assumption(self):
        if not self.treated:
            return ""
        k, op, v = self.treated; T = self.T; share = 100 * np.average(np.nan_to_num(T.c[k])[self.ok], weights=T.w[self.ok]); return f"{share:.0f}% are {T.words(k)}, which hides the original value. For them {T.words(self.y)} was {'raised by ' + format(v, 'g') + ' ' + T.meta[self.y]['unit'] if op == '+' else 'divided by ' + format(v, 'g')}: an assumption, common in population studies. The last column shows the result without it."

    def judge(self, r, straight, curved, p):
        T, x = self.T, r["factor"]; raw, base, full = r["raw"], r["base"], r["full"]; m = T.meta[x]; per = "yes against no" if T.binary(x) else f"per {self._step(x)}"
        ci = lambda e: [round(self.say_effect(e["b"] + s * stats.t.ppf(.975, e["df"]) * e["se"]), 3) for s in (-1, 1)]; sig = lambda e, a=.05: e["p"] < a; lost = lambda a, b: 1 - b["b"] / a["b"] if a["b"] else 0.0
        o = {"factor": x, "words": T.words(x), "told_by": m["told_by"], "place": PLACES[m["place"]] if m["place"] is not None else "order unknown", "per": per, "seen": round(self.say_effect(raw["b"]), 3), "after_age_sex": round(self.say_effect(base["b"]), 3), "after_all": round(self.say_effect(full["b"]), 3), "range": ci(full),
             "people": full["n"], "explains": round(100 * full["part"], 2), "p_other_people": round(p, 5), "corrected_for": [T.words(k) for k in r["early"]], "explained_by": [], "why": ""}
        f2 = full["part"] / max(1 - full["part"], 1e-9); f = math.sqrt(f2); o["hidden_factor_needs"] = round(100 * .5 * (math.sqrt(f2 * f2 + 4 * f2) - f2), 1)
        dirn = "higher" if self.say_effect(full["b"]) > 0 else "lower"; yw = T.words(self.y)
        if self.treated and not self.log and x != self.treated[0]:
            e = self.effect(x, r["early"], Y=np.where(self.ok, self.plainY, 0.0)); o["as_measured"] = round(self.say_effect(e["b"]), 3); plain_p = e
        if x in self.because:
            o.update(verdict="runs the other way", why=f"{m['words']} is a result of {yw}, so this table cannot show whether it changes {yw}."); return o
        if x in self.late and sig(full):
            o.update(verdict="runs the other way", why=f"{m['words']} comes later than {yw} in the order of events ({o['place']}), so it may be a result of it, or a sign of it, rather than a reason."); return o
        if curved:
            v, inside = self.turning(x, r["early"]); e = self.effect(x, r["early"], curve=True)
            if inside and e:
                o.update(verdict="curve", turns_at=round(v, 2), shape="lowest in the middle" if e["b"] > 0 else "highest in the middle", explains=round(100 * max(e["part"], full["part"]), 2)); o["why"] = f"{yw} is {o['shape'].split()[0]} near {v:.3g} {m['unit']}; both less and more go with a {'higher' if e['b'] > 0 else 'lower'} value."
        if "verdict" not in o:
            on = self.later(x) if straight else []; path = self.effect(x, r["early"] + on) if on else None
            if path:
                o["with_later"] = round(self.say_effect(path["b"]), 3)
            smaller = sig(full) and sig(base) and full["b"] * raw["b"] > 0
            if straight and not (sig(base) and lost(base, full) > SHRINK) and path and T.place(x) and (not sig(path) or lost(full, path) > SHRINK):
                by = self.explainers(x, r["early"], full["b"], r["early"] + on); o.update(verdict="redirected", explained_by=by); o["why"] = f"a real pattern, but it disappears when people with the same {', '.join(w for w, _ in by) or 'body and conditions'} are compared. Either {m['words']} works through that, or that is the real reason; this table cannot tell which."
            elif straight and not (sig(base) and lost(base, full) > SHRINK):
                o["verdict"] = "holds"; o["why"] = f"goes with {dirn} {yw}, also in other people and after correction for {len(r['early'])} earlier factors." + (" Both were measured on the same day, so which came first is unknown." if T.place(x) == 6 == T.place(self.y) else "")
            elif straight and sig(full) and ((sig(base) and base["b"] * full["b"] < 0) or (sig(raw) and raw["b"] * full["b"] < 0)):
                a = base if base["b"] * full["b"] < 0 else raw; o.update(verdict="turns around", explained_by=self.explainers(x, r["born"] if a is base else [], a["b"], r["early"] if a is base else r["born"])); o["why"] = f"looks like {'more' if a['b'] > 0 else 'less'} {yw} at first, but among comparable people it is the opposite. The first impression comes from " + (", ".join(w for w, _ in o["explained_by"]) or "other factors") + "."
            elif sig(raw, .01) and (not sig(base) or lost(raw, base) > SHRINK):
                o.update(verdict="explained by age and sex", explained_by=self.explainers(x, [], raw["b"], r["born"])); o["why"] = "it disappears when people of the same age and sex are compared." if not sig(base) else "most of it disappears when people of the same age and sex are compared; a small part stays, but it was not confirmed in both groups of people." if smaller else "it changes direction when people of the same age and sex are compared, but that was not confirmed in both groups of people."
            elif sig(base, .01) and (not sig(full) or lost(base, full) > SHRINK):
                o.update(verdict="explained", explained_by=self.explainers(x, r["born"], base["b"], r["early"])); o["why"] = "most of it belongs to " + (", ".join(w for w, _ in o["explained_by"]) or "several other factors together") + "."
            elif sig(full):
                o.update(verdict="not confirmed", why="visible in all people together, but not firmly in both groups of people. An idea to test on more data.")
            else:
                o.update(verdict="no link", why="nothing beyond chance after correction.")
        alike = [T.words(k) for k in self.twins(x) if m.get("of", x) != T.meta[k].get("of", k)]
        if alike and o["verdict"] in ("holds", "curve", "redirected", "turns around"):
            o["cannot_separate"] = alike; o["why"] += f" It cannot be told apart from {', '.join(alike[:3])}: they nearly always move together."
        if "as_measured" in o and o["verdict"] in ("holds", "curve", "redirected", "turns around"):     # the assumption about the medicine must not create a link by itself
            c = o["verdict"] == "curve"; a, z = (self.effect(x, r["early"], curve=True, Y=np.where(self.ok, self.plainY, 0.0)), self.effect(x, r["early"], curve=True)) if c else (plain_p, full)
            if not a or a["p"] >= .005 or a["b"] * z["b"] < 0:
                o.update(verdict="needs the assumption", why=f"visible only after the correction for {T.words(self.treated[0])}. In the values as measured it is not there, so it may come from who gets treated. Not counted as found."); o.pop("score", None)
        if T.place(x) == 5 and o["verdict"] in ("holds", "curve", "turns around", "not confirmed"):
            o["why"] += " Medicines go to people who are already ill, so only a trial can settle what this one does."
        if o["verdict"] in ("holds", "curve"):
            o["groups"] = self.groups(x, r["early"]) if o["verdict"] == "holds" else []; k = self.known(x, self.y); o["known"] = k; e2 = self.untreated(x, r["early"]) if o["verdict"] == "holds" else None
            if e2:
                o["without_treated"] = e2
            s = {"seen again in other people": 3.0, "survives correction": 3.0 * min(1, max(0, 1 - max(0, lost(base, full)))) if o["verdict"] == "holds" else 2.0, "hard to explain away": 2.0 * min(1, o["hidden_factor_needs"] / 15), "source of the information": 2 * TRUST.get(m["told_by"], .5) - 1 if m["told_by"] else 0.0, "already described elsewhere": 1.0 if k else 0.0}; o["score_parts"] = {a: round(b, 1) for a, b in s.items()}; o["score"] = round(sum(s.values()), 1)
        return o

    def _step(self, x):
        z, m, s, log, _ = self.T.scale(x); u = self.T.meta[x]["unit"]; return f"{math.exp(s):.2g} times more" if log else f"{s:.3g} {u}".strip()

    def groups(self, x, names):
        """Does the link differ between groups? Reported only when the difference itself is clear and seen in both rounds."""
        T = self.T; out = []; z = T.scale(x)[0]
        for g in [k for k in self.all if T.place(k) == 0 and k != x]:
            v = T.c[g]; cut = .5 if T.binary(g) else 60 if g == "age" else float(np.nanmedian(v)); G = np.where(np.isnan(v), np.nan, (v >= cut) * 1.0); keep = self.ok & ~np.isnan(z) & ~np.isnan(G); C = block(T, [k for k in names if k != g] + [g], keep); X = np.nan_to_num(np.column_stack([z * G, z, G, C]))
            if min((G[keep] == 1).sum(), (G[keep] == 0).sum()) < 200:
                continue
            b, se, df, _ = fit(T, self.Y, X, keep)
            if pval(b, se, df) < .01 and all(np.sign(fit(T, self.Y, X, keep & h)[0]) == np.sign(b) for h in self.halves()[0]):
                a1, a0 = (self.effect(x, names, G == s) for s in (1, 0))
                if a1 and a0:
                    lab = ("yes", "no") if T.binary(g) else (f"{cut:g} and over", f"under {cut:g}"); out.append({"by": T.words(g), lab[0]: round(self.say_effect(a1["b"]), 3), lab[1]: round(self.say_effect(a0["b"]), 3), "opposite": bool(a1["b"] * a0["b"] < 0 and a1["p"] < .05 and a0["p"] < .05)})
        return out

    def untreated(self, x, names):
        """The same link among people without the treatment that is given for this outcome."""
        t = [k for k in self.because if self.T.place(k) == 5 and self.T.binary(k) and self.T.meta[k]["because_of"] != "*"]
        if not t:
            return None
        e = self.effect(x, names, self.T.c[t[0]] == 0); return {"treatment": self.T.words(t[0]), "effect": round(self.say_effect(e["b"]), 3), "clear": bool(e["p"] < .05)} if e else None

    # -------------------------------------------------------------- one case
    def case(self, values, found):
        """Which confirmed relations can apply to this case. values: {column: number}; found: the result of scan()."""
        T = self.T; good = [r for r in found["relations"] if r["verdict"] in ("holds", "curve", "turns around") and r["factor"] in T.c]; use = []
        for r in good:                                            # one of two twins is enough, otherwise it would count twice
            if not any(r["factor"] in self.twins(u) for u in use):
                use.append(r["factor"])
        born = [k for k in self.all if T.place(k) == 0]; curves = {r["factor"] for r in good if r["verdict"] == "curve"}; names = list(dict.fromkeys(born + use)); keep = self.ok.copy()
        for k in names:
            keep &= ~np.isnan(T.c[k])
        if keep.sum() < 300:
            raise ValueError("too few people with all of these answers")
        feat = lambda k: [T.scale(k)[0]] + ([T.scale(k)[0] ** 2] if k in curves or (not T.binary(k) and T.place(k) == 0) else []); Z = [f for k in names for f in feat(k)]; w = np.sqrt(T.w[keep]); X = np.column_stack([np.nan_to_num(a) for a in Z] + [np.ones(T.n)])[keep]; b = np.linalg.lstsq(X * w[:, None], self.Y[keep] * w, rcond=None)[0]; res = self.Y[keep] - X @ b; spread = math.sqrt(np.average(res ** 2, weights=T.w[keep])); i = 0; rows, skipped, total = [], [], 0.0
        def norm(k, v):
            _, m, s, log, (lo, hi) = T.scale(k); v = min(max(v, lo), hi); return v if T.binary(k) else ((math.log(v) if log else v) - m) / s
        B = [k for k in born if values.get(k) is not None]; around = keep.copy()
        for k in B:
            around &= (np.abs(T.c[k] - values[k]) <= (0 if T.binary(k) else 5 if k == "age" else .5 * np.nanstd(T.c[k])))
        if around.sum() < 60:
            around = keep
        wa = T.w[around]; typical = np.average(self.Y[around], weights=wa)
        for k in names:
            n = len(feat(k)); c = b[i:i + n]; i += n
            if k in born:
                continue
            r = next(q for q in good if q["factor"] == k); v = values.get(k)
            if v is None:
                skipped.append({"words": r["words"], "why": "no value given"}); continue
            lo, hi = T.scale(k)[4]; q = norm(k, float(v)); pw = [q, q * q][:n]; usual = [np.average(a[around], weights=wa) for a in feat(k)]; part = float(sum(a * (u - t) for a, u, t in zip(c, pw, usual))); total += part
            tv = np.nanmedian(T.c[k][around]); note = "outside the values that were studied" if not T.binary(k) and not lo <= float(v) <= hi else ""
            rows.append({"factor": k, "words": r["words"], "value": v, "unit": T.meta[k]["unit"], "usual": round(float(np.average(T.c[k][around], weights=wa)) if T.binary(k) else float(tv), 2), "shift": round(self.say_effect(part), 2), "score": r.get("score"), "applies": abs(part) > .1 * spread and not note, "note": note or ("" if abs(part) > .1 * spread else "close to usual: explains little here")})
        rows.sort(key=lambda r: -abs(r["shift"])); back = lambda v: math.exp(v + 0) if self.log else v * self.mult + (0 if self.bin else 0); mid = T.scale(self.y)[1]; off = 0.0 if self.bin else mid
        out = {"outcome": T.words(self.y), "unit": "%" if self.bin else T.meta[self.y]["unit"], "similar_people": int(around.sum()), "similar_by": [T.words(k) for k in B], "usual_value": round(back(typical + off), 1), "expected_here": round(back(typical + total + off), 1), "spread": round(100 * (math.exp(spread) - 1) if self.log else spread * self.mult, 1), "factors": rows, "not_used": skipped, "because": [T.words(k) for k in self.because if values.get(k)]}
        if self.treated and values.get(self.treated[0]) and not self.log:
            _, op, v = self.treated; down = (lambda a: round(a - v, 1)) if op == "+" else (lambda a: round(a * v, 1)); out["usual_value"], out["expected_here"], out["on_treatment"] = down(out["usual_value"]), down(out["expected_here"]), T.words(self.treated[0])
        seen = values.get(self.y)
        if seen is not None and out.get("on_treatment"):
            seen_as = seen; seen = seen + v if op == "+" else seen / v
        else:
            seen_as = seen
        if seen is not None and not self.bin:
            v = math.log(max(seen, 1e-9)) if self.log else float(seen); left = v - off - typical - total; out.update(seen=seen_as, unexplained=round(self.say_effect(left), 1), unexplained_in_spreads=round(left / spread, 1))
        return plain(out)
