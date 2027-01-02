"""Judge the variables of a table: how objective, how fair, how important; what to score lower or leave out.  numpy, scikit-learn.

Taras's question (2026-12 and 2027-01-02): which variables are objective, fair and important, and what should count less or not at all?
Three marks from 0 to 1, each MEASURED on the table as far as it can be, every reason told in words:

objective    who says it (device, laboratory, record: 1; counted from records .9; a doctor's judgement .7; the patient .5) is only the start;
             what a patient says gains trust as far as the objective columns confirm it on rows not used for learning
fair         1, less when it is still wrong in some group of people or places after the whole model (it means something else there), when it is missing much more often in one group, when its values shift
             between the two sets, and 0 when it is a result of the outcome
important    how much it says that the other columns do not, on rows not used for learning, against shuffled copies of real columns
             ('proven': better than every shuffled copy)
verdict      use / use with care (it helps, but somebody only says so, or it means different things for different people) / weak (not proven) / leave out
weight       what the SIMPLE model gives the column: its measured importance, NOT its objectivity. Tried on the public health survey (docs/JUDGE.md): counting less what
             patients say made predictions worse in nearly every trial, so objectivity and fairness are told to the reader and never lower a weight by themselves.

Gaps         unusual indicators: what somebody says, minus what the measured columns lead one to expect (more complaints than the body explains).
             Candidates only; learned on the learning rows, usable for new people.
Weighed      the simple model on weighted columns and gaps; made to be mixed half and half with a tree model."""
import numpy as np

START = {"instrument": 1.0, "laboratory": 1.0, "record": 1.0, "count": .9, "doctor": .7, "patient": .5}


def _boost(kind, seed=0, **o):
    from sklearn.ensemble import HistGradientBoostingClassifier as C, HistGradientBoostingRegressor as R
    return (R if kind == "number" else C)(**{**dict(max_iter=120, learning_rate=.06, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=2., random_state=seed), **o})


def _ask(m, X): return m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else m.predict(X)


def _loss(y, p, kind):
    if kind == "number": return float(((y - p) ** 2).mean() / max(y.var(), 1e-12))
    p = np.clip(p, 1e-5, 1 - 1e-5); return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def explained(X, v, seed=0):
    """(share of v that the columns X explain on unseen rows, the expected value of every row)"""
    from sklearn.model_selection import KFold
    ok = np.isfinite(v); e = np.full(len(v), np.nan); i = np.flatnonzero(ok)
    if X.shape[1] == 0 or len(i) < 100 or np.nanstd(v) == 0: return 0., e
    for a, b in KFold(3, shuffle=True, random_state=seed).split(i): e[i[b]] = _boost("number", seed).fit(X[i[a]], v[i[a]]).predict(X[i[b]])
    if (~ok).any(): e[~ok] = _boost("number", seed).fit(X[i], v[i]).predict(X[~ok])
    return float(max(0, 1 - np.mean((v[i] - e[i]) ** 2) / np.var(v[i]))), e


class Gaps:
    """said minus expected from what was measured"""
    def __init__(self, names, told, seed=0): self.names, self.told, self.seed = list(names), told, seed

    def fit(self, X):
        who = [self.told.get(n, "record") for n in self.names]; self.hard = [j for j, w in enumerate(who) if w in ("instrument", "laboratory", "record")]; self.said = []; self.models = []
        for j, w in enumerate(who):
            ok = np.isfinite(X[:, j])
            if w in ("patient", "doctor") and len(self.hard) > 1 and ok.sum() >= 100 and len(np.unique(X[ok, j])) > 4: self.said.append(j); self.models.append(_boost("number", self.seed).fit(X[ok][:, self.hard], X[ok, j]))
        self.new = [f"{self.names[j]}: more than expected" for j in self.said]; return self

    def transform(self, X): return np.column_stack([X] + [X[:, j] - m.predict(X[:, self.hard]) for j, m in zip(self.said, self.models)])


class Weighed:
    """a ridge or logistic model in which an important column can speak louder; weights from judge()"""
    def __init__(self, weights, kind="yes-no", gaps=None): self.w, self.kind, self.gaps = np.maximum(np.asarray(weights, float), .05), kind, gaps

    def _see(self, X):
        X = self.gaps.transform(X) if self.gaps else X; return X

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression, Ridge
        X = self._see(X); self.w = np.r_[self.w, np.full(X.shape[1] - len(self.w), .5)]; self.mid = np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else 0. for v in X.T]); X = np.where(np.isfinite(X), X, self.mid); self.mean, self.sd = X.mean(0), X.std(0) + 1e-9
        self.m = (Ridge(25.) if self.kind == "number" else LogisticRegression(C=.02, max_iter=500)).fit(np.clip((X - self.mean) / self.sd, -4, 4) * self.w, y); return self

    def predict(self, X):
        X = self._see(X); return _ask(self.m, np.clip((np.where(np.isfinite(X), X, self.mid) - self.mean) / self.sd, -4, 4) * self.w)


def _rank(v):
    """places from -1 to 1, missing = 0 (robust against extreme values)"""
    ok = np.isfinite(v); r = np.zeros(len(v)); x = v[ok]
    if len(x) > 1: u = np.sort(x); r[ok] = (np.searchsorted(u, x, "left") + np.searchsorted(u, x, "right")) / len(x) - 1
    return r


def shift(a, b):
    """how differently a column looks in two sets: (difference in missing, largest distance between the two distributions)"""
    i, j = np.isfinite(a), np.isfinite(b); d = 0.
    if i.sum() > 30 and j.sum() > 30: q = np.concatenate([a[i], b[j]]); d = float(np.abs(np.searchsorted(np.sort(a[i]), q, "right") / i.sum() - np.searchsorted(np.sort(b[j]), q, "right") / j.sum()).max())
    return float(abs(i.mean() - j.mean())), d


def judge(X, names, y, told, kind="yes-no", groups=None, other=None, result_of=(), seed=0, repeats=5):
    """X numbers (nan = missing); told {name: who}; groups {name of a grouping: labels}; other: the same columns of the set the model will meet. -> [{...}] in the order of names"""
    from sklearn.model_selection import KFold, StratifiedKFold
    dead = {}                                                                       # these go first: a result of the outcome in the model would hide everything else
    for j, c in enumerate(names):
        if c in result_of: dead[j] = "a result of the outcome, not a sign of it"
        elif not np.nanstd(X[:, j]) > 0 or other is not None and not np.isfinite(other[:, j]).any(): dead[j] = "says nothing in one of the two sets"
    if dead:
        live = [j for j in range(len(names)) if j not in dead]; known = iter(judge(X[:, live], [names[j] for j in live], y, told, kind, groups, None if other is None else other[:, live], (), seed, repeats) if live else [])
        return [{"name": c, "told_by": told.get(c, "record"), "objective": START.get(told.get(c, "record"), .7), "fair": 0., "important": 0., "proven": False, "gain": 0., "verdict": "leave out", "weight": 0., "why": dead[j]} if j in dead else next(known) for j, c in enumerate(names)]
    n, p = X.shape; y = np.asarray(y, float); rng = np.random.default_rng(seed); groups = groups or {}; hard = [j for j, c in enumerate(names) if told.get(c, "record") in ("instrument", "laboratory", "record")]
    fake = rng.choice(p, min(10, p), replace=False); Z = np.column_stack([X] + [X[rng.permutation(n), j] for j in fake]); drop = np.zeros((repeats * 3, Z.shape[1])); r = 0; out_p = np.zeros(n)
    for k in range(repeats):
        for a, b in (KFold if kind == "number" else StratifiedKFold)(3, shuffle=True, random_state=seed + k).split(Z, None if kind == "number" else y):
            m = _boost(kind, seed + k).fit(Z[a], y[a]); q = _ask(m, Z[b]); base = _loss(y[b], q, kind); out_p[b] += q / repeats
            for j in range(Z.shape[1]): Q = Z[b].copy(); Q[:, j] = rng.permutation(Q[:, j]); drop[r, j] = _loss(y[b], _ask(m, Q), kind) - base
            r += 1
    mean, sd = drop.mean(0), drop.std(0) / np.sqrt(max(1, len(drop) / 2)) + 1e-12; chance = max(0., float(mean[p:].max())); top = max(mean[:p].max(), 1e-12); rest = y - out_p; R = np.column_stack([_rank(X[:, j]) for j in range(p)]); C = np.nan_to_num(np.corrcoef(R.T)) if p > 1 else np.ones((1, 1))
    spread = np.clip(out_p * (1 - out_p), 1e-4, None) if kind != "number" else np.full(n, rest.var()); tests = []
    for j in range(p):                                                              # fair: after the whole model, is the column still wrong in some group? (score test per group, then: do the groups agree)
        for g, lab in groups.items():
            L = [x for x in np.unique(lab) if (lab == x).sum() >= 60]; u = R[:, j]; z = []
            if len(L) < 2 or u.std() == 0 or sum(((lab == x).mean() * (u[lab == x].mean() - u.mean()) ** 2) for x in L) > .5 * u.var(): continue     # the column IS the grouping
            for x in L:
                i = lab == x; h = u[i] - u[i].mean(); e = rest[i] - rest[i].mean(); I = (h * h * spread[i]).sum()
                if I > 1e-6 and np.isfinite(X[i, j]).sum() > 30: z.append(((h @ e) / I, I))
            if len(z) > 1: b, I = np.array(z).T; m0 = (b @ I) / I.sum(); tests.append((j, g, ((b - m0) ** 2 * I).sum() - (len(b) - 1), len(b) - 1, bool((b * np.sqrt(I)).min() < -2 and (b * np.sqrt(I)).max() > 2)))
    limit = np.sqrt(2 * np.log(max(2, len(tests)))); out = []
    for j, c in enumerate(names):
        v, who, why = X[:, j], told.get(c, "record"), []; ok = np.isfinite(v); o = START.get(who, .7)
        if who in ("patient", "doctor") and len(hard) > 1: q, _ = explained(X[:, [h for h in hard if h != j]], v, seed); o += (1 - o) * min(1, q * 1.5); why.append(f"said by {'the patient' if who == 'patient' else 'a doctor'}; measured columns confirm {q:.0%} of it")
        f = 1.0
        for g, lab in groups.items():
            miss = [1 - ok[lab == x].mean() for x in np.unique(lab) if (lab == x).sum() >= 60]
            if len(miss) > 1 and max(miss) - min(miss) > .1: f -= min(.4, max(miss) - min(miss)); why.append(f"missing {min(miss):.0%} to {max(miss):.0%} of the time, depending on {g}")
        for i, g, x, d, flip in tests:
            if i == j and x > limit * np.sqrt(2 * d) + 1: f -= .4 if flip else .2; why.append(f"means {'the opposite' if flip else 'something else'} in some {g}")
        if other is not None:
            d1, d2 = shift(v, other[:, j])
            if max(d1, d2) > .15: f -= min(.5, max(d1, d2)); why.append(f"other values in the other set (by {max(d1, d2):.0%})")
        twin = [names[i] for i in np.argsort(-np.abs(C[j])) if i != j and abs(C[j, i]) > .8]
        if twin: why.append(f"says nearly the same as {twin[0]}")
        f = float(max(.1, f)); sure = bool(mean[j] - 2 * sd[j] > 0 and mean[j] > chance); imp = float(np.sqrt(max(0, mean[j]) / top)); good = o * f
        verdict = "leave out" if mean[j] <= 0 and not twin else "weak" if not sure else "use" if good >= .6 else "use with care"
        out.append({"name": c, "told_by": who, "objective": round(float(o), 2), "fair": round(f, 2), "important": round(imp, 2), "proven": sure, "gain": float(mean[j]), "verdict": verdict, "weight": round(imp, 2), "why": "; ".join(why)})
    return out
