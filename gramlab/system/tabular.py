"""Predict: a table in, checked predictions out. For competitions and everyday tables; numpy, scipy and scikit-learn on a CPU.

learn(): reads the columns, looks for traps (a column that gives the answer away, repeated rows, a test file unlike the training file), trains
established methods and gramlab's own (nodes.py) on the same folds, blends them, and scores everything only on rows a model has not seen.
Every estimate comes with a range; 'nothing learned' (the average, or the usual class) is always shown beside it.
"""
import csv, io, json, math, pickle, re, threading, time
from pathlib import Path
import numpy as np
from .nodes import Nodes

EMPTY = {"", "na", "n/a", "nan", "null", "none", "?", "-", "#n/a"}
NUM = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
DATES = ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M", "%m/%d/%Y", "%m/%d/%Y %H:%M", "%d.%m.%Y", "%Y/%m/%d", "%m/%d/%y")
SAY = {"number": "a number", "yes-no": "yes or no", "classes": "one of several classes"}


# ------------------------------------------------------------------ reading
def read_table(b):
    """{column: [text]} from the bytes of a CSV or TSV file"""
    for enc in ("utf-8-sig", "cp1251" if re.search(rb"[\xc0-\xff]{4}", b[:20000]) else "cp1252", "latin-1"):
        try: t = b.decode(enc); break
        except UnicodeDecodeError: continue
    first = t[:t.find("\n") if "\n" in t else None]; sep = max(",;\t|", key=first.count); rows = list(csv.reader(io.StringIO(t), delimiter=sep))
    rows = [r for r in rows if any(x.strip() for x in r)]
    if len(rows) < 2: raise ValueError("no rows found: a table needs one line of column names and one line per case")
    head, seen = [], {}
    for i, h in enumerate(rows[0]):
        h = h.strip() or f"column {i + 1}"; seen[h] = seen.get(h, 0) + 1; head.append(h if seen[h] == 1 else f"{h} ({seen[h]})")
    bad = sum(len(r) != len(head) for r in rows[1:]); rows = [r + [""] * (len(head) - len(r)) for r in rows[1:]]
    if bad > .02 * len(rows) + 1: raise ValueError(f"{bad} rows do not have the same number of fields as the first line; the separator may be wrong")
    return {h: [r[i].strip() for r in rows] for i, h in enumerate(head)}


def number(x):
    x = x.strip().replace("\u2212", "-")
    if x.lower() in EMPTY: return None
    y = x.rstrip("%").strip().lstrip("$€£").strip()
    if re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", y): y = y.replace(",", "")
    return float(y) if NUM.fullmatch(y) else None


def day(x, forms=DATES):
    import datetime as dt
    x = re.sub(r"(?:\.\d+)?(?:Z|[+-]\d\d:?\d\d)$", "", x) if "T" in x or x.count(":") > 1 else x
    for f in forms:
        try: return dt.datetime.strptime(x, f), f
        except ValueError: pass
    return None, None


def look(name, v):
    """what a column is"""
    full = [x for x in v if x.lower() not in EMPTY]; n = len(full); u = len(set(full)); o = {"name": name, "missing": len(v) - n, "different": u}
    if not n or u == 1 and n == len(v): return {**o, "type": "constant"}
    nums = [number(x) for x in full[:3000]]; share = sum(x is not None for x in nums) / len(nums)
    isid = re.search(r"(?:^|[_ ])(?:id|uuid|index|no|nr|key)$|Id$|ID$", name) or name.lower() in ("id", "index", "row", "unnamed: 0", "column 1")
    if share > .97:
        z = np.array([x for x in nums if x is not None]); whole = np.all(z == np.round(z))
        if u > .98 * n and n > 30 and whole and (isid or len(z) > 2 and np.all(np.abs(np.diff(z)) == 1)): return {**o, "type": "id"}
        return {**o, "type": "number", "low": float(z.min()), "high": float(z.max())}
    d = [day(x)[0] for x in full[:300]]
    if sum(x is not None for x in d) > .95 * len(d): return {**o, "type": "date", "form": max({day(x)[1] for x in full[:300]} - {None}, key=lambda f: sum(day(x, (f,))[0] is not None for x in full[:300]))}
    words = np.mean([len(x.split()) for x in full[:2000]])
    if words >= 4 and u > .3 * n: return {**o, "type": "text"}
    if u > .9 * n and n > 30: return {**o, "type": "id"} if isid or words < 1.5 else {**o, "type": "text"}
    return {**o, "type": "category"}


def kind_of(v):
    full = [x for x in v if x.lower() not in EMPTY]; u = set(full)
    if len(u) < 2: raise ValueError("the column to predict has only one value")
    nums = [number(x) for x in full]
    if len(u) == 2: return "yes-no"
    if all(x is not None for x in nums) and (len(u) > 15 or any(x != round(x) for x in nums)): return "number"
    if len(u) > 60 or len(u) > .5 * len(full): raise ValueError(f"the column to predict has {len(u)} different texts: too many to be classes, and they are not numbers")
    return "classes"


class Words:
    """what the words of a text column say about the answer"""
    def __init__(self, X, y, kind, K, mean):
        from sklearn.linear_model import LogisticRegression, Ridge
        self.kind, self.K, self.mean = kind, K, mean; self.m = Ridge(alpha=2.0).fit(X, y) if kind == "number" else None if len(np.unique(y)) < 2 else LogisticRegression(C=3.0, max_iter=300).fit(X, y)

    def __call__(self, Q):
        if self.m is None: return np.tile(self.mean, (Q.shape[0], 1))
        if self.kind == "number": return self.m.predict(Q)[:, None]
        P = self.m.predict_proba(Q)
        if self.K == 1: return np.log(np.clip(P[:, 1:], 1e-4, 1) / np.clip(P[:, :1], 1e-4, 1))
        out = np.zeros((Q.shape[0], self.K)); out[:, self.m.classes_.astype(int)] = P; return out


# ------------------------------------------------------------------ columns to numbers; everything that uses the answer is learned inside a fold
class Prepare:
    def __init__(self, cols, kind, extra=True): self.cols, self.kind, self.extra, self.maker = [c for c in cols if c["type"] not in ("constant", "id")], kind, extra, None

    def _raw(self, T, n):
        """the number columns and the category columns as they are, for the maker of new columns"""
        N = [c for c in self.cols if c["type"] == "number"]; G = [c for c in self.cols if c["type"] == "category"]; X = [self._plain(T.get(c["name"]) or [""] * n, c)[:, 0] for c in N]; C = np.empty((n, len(G)), object)
        for j, c in enumerate(G): C[:, j] = T.get(c["name"]) or [""] * n
        X = np.column_stack(X) if X else np.zeros((n, 0))
        if not hasattr(self, "coded"): self.coded = [j for j in range(X.shape[1]) if 2 <= len(u := np.unique(X[:, j][np.isfinite(X[:, j])])) <= 25 and (u == np.round(u)).all()]          # whole numbers with few values may be codes of a category
        C = np.column_stack([C, X[:, self.coded].astype(object)]) if self.coded else C; return X, C, [c["name"] for c in N], [c["name"] for c in G] + [N[j]["name"] for j in self.coded]

    def _answer(self, y): return (y[:, None] == np.arange(self.K)).astype(float) if self.kind == "classes" else np.asarray(y, float)[:, None]

    def fit(self, T, y, seed=0):
        """returns the training matrix; codes that use the answer are made from other rows, so a row never sees its own answer"""
        self.K = int(y.max()) + 1 if self.kind == "classes" else 1; Y = self._answer(y); self.mean = Y.mean(0); n = len(y); part = np.random.default_rng(seed).permutation(n) % 5; self.how, self.names, self.source, M = {}, [], [], []
        for c in self.cols:
            v = T[c["name"]]; name = c["name"]; t = c["type"]
            if t == "category":
                cnt = {}
                for x in v: cnt[x] = cnt.get(x, 0) + 1
                top = [x for x, k in sorted(cnt.items(), key=lambda z: -z[1]) if k >= max(5, .01 * n)][:12] if len(cnt) > 2 else sorted(cnt)[1:]; h = self.how[name] = {"top": top, "count": cnt}
                if len(cnt) > 4: h["code"] = self._codes(v, Y, np.ones(n, bool)); own = np.zeros((n, self.K))
                if len(cnt) > 4:
                    for k in range(5): m = self._codes(v, Y, part != k); i = np.flatnonzero(part == k); own[i] = np.array([m.get(v[a], self.mean) for a in i]).reshape(-1, self.K)
                M.append(self._cat(v, h, own if len(cnt) > 4 else None))
                self._name([f"{name} = {x or '(empty)'}" for x in top] + ([f"{name} (how common)"] + [f"{name} (usual answer{'' if self.K == 1 else ' ' + str(k)})" for k in range(self.K)] if len(cnt) > 4 else []), name)
            elif t == "text":
                h = self.how[name] = {}; X = self._words(v, h, True); own = np.zeros((n, self.K))
                for k in range(5): i = part == k; own[i] = self._text_model(X[~i], y[~i])(X[i])
                h["model"] = self._text_model(X, y); M.append(np.column_stack([own, [len(x) for x in v]])); self._name([f"{name} (what the words say{'' if self.K == 1 else ' ' + str(k)})" for k in range(self.K)] + [f"{name} (length)"], name)
            else: M.append(self._plain(v, c)); self._name([name] if t == "number" else [f"{name} ({x})" for x in ("day count", "year", "month", "weekday", "hour")], name)
        if self.extra and M:
            from .columns import Maker
            self.maker = Maker(self.kind, seed=seed); M.append(self.maker.fit(*self._raw(T, n)[:2], y, *self._raw(T, n)[2:])); self._name(self.maker.names, "new columns")
        return np.column_stack(M) if M else np.zeros((n, 0))

    def _name(self, N, src): self.names += N; self.source += [src] * len(N)

    def _codes(self, v, Y, use, weight=10):
        s = {}
        for a in np.flatnonzero(use): q = s.setdefault(v[a], [0, np.zeros(self.K)]); q[0] += 1; q[1] = q[1] + Y[a]
        return {x: (t + weight * self.mean) / (k + weight) for x, (k, t) in s.items()}

    def _cat(self, v, h, own=None):
        A = [[float(x == t) for t in h["top"]] for x in v]
        if "code" not in h: return np.array(A).reshape(len(v), -1)
        return np.column_stack([np.array(A).reshape(len(v), -1), [math.log1p(h["count"].get(x, 0)) for x in v], own if own is not None else np.array([h["code"].get(x, self.mean) for x in v]).reshape(-1, self.K)])

    def _plain(self, v, c):
        if c["type"] == "number": return np.array([np.nan if (x := number(a)) is None else x for a in v])[:, None]
        out = np.full((len(v), 5), np.nan)
        for i, a in enumerate(v):
            d = day(a, (c["form"],) + DATES)[0]
            if d: out[i] = d.toordinal(), d.year, d.month, d.weekday(), d.hour
        return out

    def _words(self, v, h, learn=False):
        from sklearn.feature_extraction.text import TfidfVectorizer
        if learn: h["tfidf"] = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True); return h["tfidf"].fit_transform(v)
        return h["tfidf"].transform(v)

    def _text_model(self, X, y): return Words(X, y, self.kind, self.K, self.mean)

    def transform(self, T):
        M = []; n = len(next(iter(T.values())))
        for c in self.cols:
            v = T.get(c["name"]) or [""] * n
            if c["type"] == "category": M.append(self._cat(v, self.how[c["name"]]))
            elif c["type"] == "text": h = self.how[c["name"]]; M.append(np.column_stack([h["model"](self._words(v, h)), [len(x) for x in v]]))
            else: M.append(self._plain(v, c))
        if self.maker is not None: M.append(self.maker.transform(*self._raw(T, n)[:2]))
        return np.column_stack(M) if M else np.zeros((n, 0))


# ------------------------------------------------------------------ the methods: each takes training rows and gives a function that predicts
def m_linear(X, y, kind, seed, secs): return Nodes(kind, rounds=0, seed=seed).fit(X, y)
def m_nodes(X, y, kind, seed, secs): return Nodes(kind, seed=seed, budget=secs).fit(X, y)


def m_boost(X, y, kind, seed, secs):
    from sklearn.ensemble import HistGradientBoostingClassifier as C, HistGradientBoostingRegressor as R
    small = len(y) < 1500; o = dict(max_iter=600, learning_rate=.05, early_stopping=True, n_iter_no_change=25, max_leaf_nodes=12 if small else 31, l2_regularization=1.0, random_state=seed); return (R if kind == "number" else C)(**o).fit(X, y)


def m_forest(X, y, kind, seed, secs):
    from sklearn.ensemble import ExtraTreesClassifier as C, ExtraTreesRegressor as R
    return (R if kind == "number" else C)(n_estimators=300 if len(y) < 20000 else 120, min_samples_leaf=2 if len(y) < 5000 else 5, max_features=.5 if kind == "number" else "sqrt", n_jobs=-1, random_state=seed).fit(np.nan_to_num(X, nan=-1e6), y)


def _inner(X, y, kind, seed):
    from sklearn.model_selection import train_test_split
    few = kind != "number" and np.bincount(y.astype(int)).min() < 2; return train_test_split(X, y, test_size=.15, random_state=seed, stratify=None if kind == "number" or few else y)


def m_lgb(**o):
    """LightGBM: the number of trees is found on rows kept aside, then it is trained on all rows"""
    def f(X, y, kind, seed, secs):
        import lightgbm as L
        q = {**dict(n_estimators=2000, learning_rate=.05, num_leaves=31, min_child_samples=20, subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_lambda=1., random_state=seed, n_jobs=-1, verbose=-1), **o}; M = L.LGBMRegressor if kind == "number" else L.LGBMClassifier; a, b, c, d = _inner(X, y, kind, seed)
        if len(y) < 400: q["min_child_samples"] = min(q["min_child_samples"], 8)
        m = M(**q).fit(a, c, eval_set=[(b, d)], callbacks=[L.early_stopping(50, verbose=False)]); k = max(10, int((m.best_iteration_ or 100) * 1.1)); return M(**{**q, "n_estimators": k}).fit(X, y)
    return f


def m_xgb(X, y, kind, seed, secs):
    import xgboost as G
    M = G.XGBRegressor if kind == "number" else G.XGBClassifier; q = dict(learning_rate=.05, max_depth=6, subsample=.8, colsample_bytree=.7, min_child_weight=2, reg_lambda=2., tree_method="hist", random_state=seed, n_jobs=-1, verbosity=0); a, b, c, d = _inner(X, y, kind, seed)
    m = M(n_estimators=2000, early_stopping_rounds=50, **q).fit(a, c, eval_set=[(b, d)], verbose=False); return M(n_estimators=max(10, int((m.best_iteration + 1) * 1.1)), **q).fit(X, y)


def m_cat(X, y, kind, seed, secs):
    import catboost as B
    q = dict(learning_rate=.06, depth=6, l2_leaf_reg=3, random_seed=seed, verbose=False, allow_writing_files=False, thread_count=-1); M = B.CatBoostRegressor if kind == "number" else B.CatBoostClassifier; a, b, c, d = _inner(X, y, kind, seed)
    m = M(iterations=1500, early_stopping_rounds=50, **q).fit(a, c, eval_set=(b, d)); return M(iterations=max(10, int((m.best_iteration_ + 1) * 1.1)), **q).fit(X, y)


PARTNERS = {"lightgbm": {"lgb": ("LightGBM", m_lgb()), "lgb-small": ("LightGBM, small trees", m_lgb(num_leaves=6, learning_rate=.04, colsample_bytree=.5, min_child_samples=30)), "lgb+": ("LightGBM, new columns", m_lgb()), "lgb-random": ("LightGBM, random splits", m_lgb(extra_trees=True, num_leaves=48, colsample_bytree=.6, reg_lambda=5.))},
            "catboost": {"cat": ("CatBoost", m_cat), "cat+": ("CatBoost, new columns", m_cat)}, "xgboost": {"xgb": ("XGBoost", m_xgb)}}


def partners(install=False):
    """the strong methods that are on this computer join the list; install: fetch the missing ones first (LightGBM MIT, XGBoost and CatBoost Apache-2.0)"""
    import importlib.util, subprocess, sys
    miss = [k for k in PARTNERS if importlib.util.find_spec(k) is None]
    if miss and install: subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *miss], capture_output=True, timeout=1800); importlib.invalidate_caches()
    for k, M in PARTNERS.items():
        if importlib.util.find_spec(k) is not None: METHODS.update({a: b for a, b in M.items() if a not in METHODS})
    return [k for k in PARTNERS if importlib.util.find_spec(k) is None]


METHODS = {"linear": ("Linear", m_linear), "boosting": ("Gradient boosting", m_boost), "forest": ("Random trees", m_forest), "nodes": ("Nodes (own method)", m_nodes)}

OWN = tuple(METHODS); ORDER = ("cat", "nodes", "lgb", "cat+", "lgb-small", "lgb+", "linear", "forest", "lgb-random", "boosting", "xgb")          # when time is short the last ones are left out

class Member:
    """a trained method and how many columns it reads: only the members with '+' see the columns the program made itself (columns.py)"""
    def __init__(self, model, n): self.model, self.n = model, n


def ask(m, X, kind, name=""):
    """one column for a number or yes-no, one per class otherwise"""
    if isinstance(m, Member): X, m = X[:, :m.n], m.model
    X = np.nan_to_num(X, nan=-1e6) if name == "forest" else X
    if isinstance(m, Nodes): return m.predict(X)
    if kind == "number": return m.predict(X)
    p = m.predict_proba(X); return p[:, 1] if kind == "yes-no" else p


# ------------------------------------------------------------------ marks
def loss(kind, y, p):
    """per row, smaller is better"""
    if kind == "number": return (y - p) ** 2
    if kind == "yes-no": q = np.clip(p, 1e-6, 1 - 1e-6); return -np.where(y > 0, np.log(q), np.log(1 - q))
    q = np.clip(p, 1e-6, 1); return -np.log((q / q.sum(1, keepdims=True))[np.arange(len(y)), y.astype(int)])


def auc(y, p):
    from scipy.stats import rankdata
    r = rankdata(p); a = y > 0; n = a.sum(); return float((r[a].sum() - n * (n + 1) / 2) / max(1, n * (~a).sum()))


def marks(kind, y, p):
    if kind == "number": e = y - p; return {"usual miss (RMSE)": float(np.sqrt((e ** 2).mean())), "average miss (MAE)": float(np.abs(e).mean()), "explained (R2)": float(1 - (e ** 2).mean() / y.var())}
    if kind == "yes-no": return {"ranking (AUC)": auc(y, p), "log loss": float(loss(kind, y, p).mean()), "right": float(((p > .5) == (y > 0)).mean())}
    from sklearn.metrics import f1_score
    k = p.argmax(1); return {"right": float((k == y).mean()), "log loss": float(loss(kind, y, p).mean()), "macro F1": float(f1_score(y, k, average="macro"))}


def blend(P, y, kind, steps=25):
    """how much of each method: added one at a time while the mix gets better (Caruana and others, 2004)"""
    names = list(P); w = {m: 0 for m in names}; mix, best = 0, np.inf
    for t in range(steps):
        s = {m: loss(kind, y, (mix * t + P[m]) / (t + 1)).mean() for m in names}; m = min(s, key=s.get)
        if s[m] >= best - 1e-9 and t > 0: break
        best = s[m]; mix = (mix * t + P[m]) / (t + 1); w[m] += 1
    k = sum(w.values()); return {m: v / k for m, v in w.items()}


def folds_for(y, kind, T, k, group=None, order=None, seed=1):
    """rows of one group stay together; with a time column the model is always tested on later rows"""
    from sklearn.model_selection import KFold, StratifiedKFold, GroupKFold
    n = len(y)
    if order:
        c = look(order, T[order]); v = [number(x) if c["type"] in ("number", "id") else (day(x)[0] and day(x)[0].timestamp()) for x in T[order]]
        if sum(x is None for x in v): raise ValueError(f"the time column '{order}' has rows without a readable time")
        i = np.argsort(np.array(v, float), kind="stable"); cut = np.linspace(n * .4, n, k + 1).astype(int); return [(i[:a], i[a:b]) for a, b in zip(cut, cut[1:])]
    if group: g = np.unique(T[group], return_inverse=True)[1]; return list(GroupKFold(min(k, g.max() + 1)).split(y, y, g))
    if kind == "number" or np.bincount(y.astype(int)).min() < k: return list(KFold(k, shuffle=True, random_state=seed).split(y))
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(y, y))


# ------------------------------------------------------------------ traps
def traps(cols, X, names, source, y, kind, T, test, Xt, say):
    out = []; n = len(y); rng = np.random.default_rng(0); i = rng.permutation(n)[:4000]
    from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
    from sklearn.model_selection import cross_val_predict
    for j, nm in enumerate(names):
        v = np.nan_to_num(X[i, j], nan=-1e6)[:, None]
        if len(np.unique(v)) < 2 or "usual answer" in nm or "words say" in nm or source[j] == "new columns": continue
        t = (DecisionTreeRegressor if kind == "number" else DecisionTreeClassifier)(max_depth=6, min_samples_leaf=max(3, len(i) // 200))
        try: p = cross_val_predict(t, v, y[i], cv=3, method="predict" if kind != "yes-no" else "predict_proba")
        except ValueError: continue
        q = 1 - ((y[i] - p) ** 2).mean() / y[i].var() if kind == "number" else auc(y[i], p[:, 1]) if kind == "yes-no" else (p == y[i]).mean()
        if q > (.985 if kind != "classes" else .98): out.append({"what": "answer given away?", "column": source[j], "text": f"'{nm}' alone almost gives the answer ({q:.3f}). If it is known only after the answer, leave it out: the scores below would be false."})
    keys = [c["name"] for c in cols if c["type"] not in ("id", "constant")]; R = list(zip(*[T[k] for k in keys])) if keys else []; rep = len(R) - len(set(R))
    if rep > .01 * n: out.append({"what": "repeated rows", "text": f"{rep} rows repeat another row in every column. If they are the same case, the scores are too good; remove the copies."})
    if kind != "number":
        c = np.bincount(y.astype(int)); m = c.min() / n
        if m < .05: out.append({"what": "rare answer", "text": f"The rarest answer is only {m:.1%} of the rows: 'right' says little here, look at ranking and log loss."})
    if n < 300: out.append({"what": "few rows", "text": f"Only {n} rows: the ranges are wide, and small differences between methods mean nothing."})
    if Xt is not None and len(Xt) > 30:
        a = rng.permutation(n)[:3000]; b = rng.permutation(len(Xt))[:3000]; keep = [j for j, nm in enumerate(names) if "usual answer" not in nm and "words say" not in nm]; A = np.concatenate([X[a][:, keep], Xt[b][:, keep]]); z = np.r_[np.zeros(len(a)), np.ones(len(b))]
        from sklearn.ensemble import HistGradientBoostingClassifier as C
        p = cross_val_predict(C(max_iter=80), A, z, cv=3, method="predict_proba")[:, 1]; q = auc(z, p)
        if q > .65:
            d = sorted(((abs(auc(z, np.nan_to_num(A[:, k], nan=-1e6)) - .5), names[j]) for k, j in enumerate(keep)), reverse=True)[:3]
            out.append({"what": "test file is different", "text": f"The file to predict can be told from the training file ({q:.2f}; 0.5 = alike), most by {', '.join(x[1] for x in d)}. Expect worse results there than the scores say."})
    return out


# ------------------------------------------------------------------ what the model says about the columns
def explain(ms, w, prep, X, y, kind, unit):
    """importance: how much worse the mix gets when a column is shuffled; and where the effect of one column depends on another"""
    rng = np.random.default_rng(0); i = rng.permutation(len(y))[:1500]; X, y = X[i], y[i]; f = lambda Q: sum(w[m] * ask(ms[m], Q, kind, m) for m in ms if w[m] > 0); base = loss(kind, y, f(X)).mean(); imp = []
    for s in dict.fromkeys(prep.source):
        J = [j for j, q in enumerate(prep.source) if q == s]; Q = X.copy(); Q[:, J] = X[rng.permutation(len(X))][:, J]; imp.append((float(loss(kind, y, f(Q)).mean() - base), s))
    imp.sort(reverse=True); tot = sum(max(0, a) for a, _ in imp) or 1; top = [{"column": s, "share": round(max(0, a) / tot, 3)} for a, s in imp[:12]]
    nd = ms.get("nodes"); nd = nd.model if isinstance(nd, Member) else nd; found = {}; out = []
    if nd is not None and kind != "classes":
        for _, tree in nd.trees:
            for path, S, c, g in tree:
                for j in S:
                    a = path[-1][0]
                    if prep.source[a] != prep.source[j] and not any(k in prep.names[q] for q in (a, j) for k in ("(how common)", "(usual answer", "(what the words")): found[(a, j)] = found.get((a, j), 0) + g * abs(float(c[1 + S.index(j), 0]))
        F = lambda Q: nd.raw(Q[:, :ms["nodes"].n])[:, 0] * (nd.ys if kind == "number" else 1)
        for (a, j), _ in sorted(found.items(), key=lambda z: -z[1])[:14]:
            v, u = X[:, j], X[:, a]; ok = np.isfinite(u); vals = np.unique(v[np.isfinite(v)])
            if ok.sum() < 60 or len(vals) < 2: continue
            lo, hi = (vals[0], vals[-1]) if len(vals) == 2 else np.quantile(v[np.isfinite(v)], (.25, .75)); q = np.quantile(u[ok], (.33, .67)); two = len(np.unique(u[ok])) == 2; low, high = ok & (u <= q[0]) if not two else u == u[ok].min(), ok & (u >= q[1]) if not two else u == u[ok].max()
            if lo == hi or low.sum() < 20 or high.sum() < 20: continue
            def eff(r): A, B = X[r].copy(), X[r].copy(); A[:, j], B[:, j] = lo, hi; return F(B) - F(A)
            e0, e1 = eff(low), eff(high); d = abs(e0.mean() - e1.mean()); size = max(abs(e0.mean()), abs(e1.mean()))
            if size < 1e-9 or d < .35 * size: continue
            say = lambda e: (f"{e:+,.0f}" if abs(e) >= 100 else f"{e:+.3g}") if kind == "number" else f"odds x{math.exp(e):.2f}"; b = prep.names[a]
            out.append({"column": prep.names[j], "from": round(float(lo), 4), "to": round(float(hi), 4), "depends_on": b, "low": say(e0.mean()), "high": say(e1.mean()), "low_is": f"{b} {'no' if two else 'up to ' + format(q[0], '.4g')}", "high_is": f"{b} {'yes' if two else 'from ' + format(q[1], '.4g')}", "d": float(d)})
    out.sort(key=lambda o: -o["d"]); return top, out[:6]


# ------------------------------------------------------------------ all together
def learn(train, target, test=None, leave=(), kind=None, group=None, order=None, minutes=20, folds=5, say=lambda m: None, seed=0, methods=None, extra=True):
    """train, test: {column: [text]}. Returns (result, predictions, model)."""
    methods = list(methods or sorted(METHODS, key=lambda m: ORDER.index(m) if m in ORDER else 99)); t0 = time.time(); T = {k: list(v) for k, v in train.items()}
    if target not in T: raise ValueError(f"there is no column '{target}'")
    known = [i for i, x in enumerate(T[target]) if x.lower() not in EMPTY]; dropped = len(T[target]) - len(known)
    if test is None and dropped > 0:                                        # rows without an answer are the ones to predict
        ask_rows = [i for i, x in enumerate(T[target]) if x.lower() in EMPTY]; test = {k: [v[i] for i in ask_rows] for k, v in T.items() if k != target}
    T = {k: [v[i] for i in known] for k, v in T.items()}; raw = T.pop(target); n = len(raw)
    if n < 40: raise ValueError(f"only {n} rows with an answer: at least 40 are needed for a fair test")
    kind = kind or kind_of(raw)
    if kind == "number": y = np.array([np.nan if number(x) is None else number(x) for x in raw]); names = None
    else:
        names = sorted(set(raw), key=lambda x: (number(x) is None, number(x) or 0, x)); yes = {"yes", "true", "y", "1", "1.0", "positive", "да"}
        if len(names) == 2 and names[0].lower() in yes: names = names[::-1]
        ix = {x: i for i, x in enumerate(names)}; y = np.array([ix[x] for x in raw]); kind = "yes-no" if len(names) == 2 else "classes"
    if kind == "number" and np.isnan(y).any(): raise ValueError("some answers are not numbers")
    cols = [look(k, v) for k, v in T.items() if k not in leave]
    if test is not None:
        lost = [c["name"] for c in cols if c["name"] not in test and c["type"] not in ("constant", "id")]; cols = [c for c in cols if c["name"] in test or c["type"] in ("constant", "id")]
    else: lost = []
    if group: cols = [c if c["name"] != group else {**c, "type": "id"} for c in cols]
    if not [c for c in cols if c["type"] not in ("constant", "id")]: raise ValueError("no usable columns are left")
    k = folds if n < 30000 else 3; S = folds_for(y, kind, T, k, group, order); sub = lambda D, i: {a: [b[j] for j in i] for a, b in D.items()}
    P = {m: np.full((n, len(names)) if kind == "classes" else n, np.nan) for m in methods}; Q = {m: 0 for m in methods}; base = np.zeros_like(P[methods[0]]); models, took = [], {m: 0 for m in methods}; warn, tops, left = [], [], minutes * 60; skipped = []
    for f, (a, b) in enumerate(S):
        say(f"part {f + 1} of {len(S)}: reading the columns"); prep = Prepare(cols, kind, extra); Ta = sub(T, a)
        if kind == "classes" and len(np.unique(y[a])) < len(names): raise ValueError("a class is too rare to appear in every part; join rare classes or leave them out")
        Xa = prep.fit(Ta, y[a], seed + f); Xb = prep.transform(sub(T, b)); Xt = prep.transform(test) if test is not None else None
        if f == 0: say("looking for traps"); warn = traps(cols, Xa, prep.names, prep.source, y[a], kind, Ta, test, Xt, say)
        base[b] = y[a].mean() if kind != "classes" else np.bincount(y[a], minlength=len(names)) / len(a); ms = {}
        for m in list(methods):
            if f == 0 and len(methods) > 3 and m not in methods[:3] and time.time() - t0 > left / len(S): methods.remove(m); skipped.append(METHODS[m][0]); continue          # the first part shows what fits into the time
            say(f"part {f + 1} of {len(S)}: {METHODS[m][0]}"); t = time.time(); room = max(5, (left - (time.time() - t0)) / (len(S) - f) * .6)
            n_ = Xa.shape[1] if m.endswith("+") else Xa.shape[1] - (len(prep.maker.names) if prep.maker else 0)
            if m.endswith("+") and f == 0 and n_ == Xa.shape[1] - (len(prep.maker.names) if prep.maker else 0): methods.remove(m); continue          # no new column was worth it
            try: ms[m] = Member(METHODS[m][1](Xa[:, :n_], y[a], kind, seed + f, room), n_); P[m][b] = ask(ms[m], Xb, kind, m); took[m] += time.time() - t
            except Exception as e:
                if m in OWN: raise
                methods.remove(m); skipped.append(f"{METHODS[m][0]} ({type(e).__name__})"); ms.pop(m, None); continue
            if Xt is not None: Q[m] = Q[m] + ask(ms[m], Xt, kind, m) / len(S)
        models.append((prep, ms, b, Xb))
    done = np.concatenate([b for *_, b, _ in models]) if order else np.arange(n); say("mixing the methods"); yy = y[done]; PP = {m: P[m][done] for m in methods}; w = blend(PP, yy, kind)
    fold = np.zeros(n, int)
    for f, (_, b) in enumerate(S): fold[b] = f
    fold = fold[done]; mix = np.zeros_like(PP[methods[0]])                          # for an honest score the mix for each part is chosen on the other parts
    for f in np.unique(fold):
        wf = blend({m: PP[m][fold != f] for m in methods}, yy[fold != f], kind) if len(np.unique(fold)) > 1 else w; mix[fold == f] = sum(wf[m] * PP[m][fold == f] for m in methods)
    g = np.random.default_rng(0); gi = np.unique([T[group][i] for i in done], return_inverse=True)[1] if group else np.arange(len(yy)); G = gi.max() + 1; draws = [np.bincount(g.integers(0, G, G), minlength=G) for _ in range(400)]
    L0 = loss(kind, yy, base[done]); rows = []
    def line(name, p, secs, share):
        L = loss(kind, yy, p); d = [1 - (L * c[gi]).sum() / (L0 * c[gi]).sum() for c in draws]; return {"method": name, "seconds": round(secs, 1), "share": share, "loss": float(L.mean()), "better_than_nothing": float((L0 - L).mean() / L0.mean()), "range": [float(x) for x in np.percentile(d, (2.5, 97.5))], **marks(kind, yy, p)}
    rows = [line("Nothing learned", base[done], 0, None)] + [line(METHODS[m][0], PP[m], took[m], round(w[m], 2)) for m in methods] + [line("Mix of all", mix, sum(took.values()), None)]
    say("explaining"); prep, ms, b, Xb = models[0]; tops, depends = explain(ms, w, prep, Xb, y[b], kind, "")
    res = {"target": target, "kind": kind, "kind_words": SAY[kind], "names": names, "rows": n, "to_predict": len(next(iter(test.values()))) if test else 0, "columns": cols, "not_in_test": lost, "folds": len(S), "tested_on": "later rows only" if order else f"whole groups of '{group}' kept apart" if group else "rows kept apart",
           "warnings": warn, "methods": rows, "left_out": skipped, "mix": {METHODS[m][0]: round(w[m], 2) for m in methods if w[m] > 0}, "important": tops, "depends": depends, "minutes": round((time.time() - t0) / 60, 1)}
    if kind == "number":                                                    # a range for every prediction: from the misses on rows not seen, wider where predictions are larger if the misses grow
        e = np.abs(yy - mix); o = np.argsort(mix); bins = np.array_split(o, min(10, max(1, len(o) // 60))); size = [np.quantile(e[i], min(1, .8 * (1 + 1 / len(i)))) for i in bins]; at = [mix[i].mean() for i in bins]; size = np.maximum.accumulate(size).tolist() if np.corrcoef(range(len(size)), size)[0, 1] > .8 and len(size) > 3 else [float(np.quantile(e, .8))] * len(size); res["range"] = {"at": [float(x) for x in at], "size": [float(x) for x in size]}
    elif kind == "yes-no": q = np.argsort(mix); res["honest"] = [{"said": round(float(mix[i].mean()), 3), "happened": round(float(yy[i].mean()), 3), "rows": len(i)} for i in np.array_split(q, min(10, max(2, len(q) // 40)))]
    pred = finish(sum(w[m] * Q[m] for m in methods), res) if test is not None else None
    return res, pred, {"parts": [(p, {m: ms[m] for m in ms if w[m] > 0}) for p, ms, *_ in models], "mix": w, "kind": kind, "result": res}


def finish(p, res):
    """columns of the predictions file"""
    if res["kind"] == "number": r = np.interp(p, res["range"]["at"], res["range"]["size"]); return {res["target"]: p, "low (80%)": p - r, "high (80%)": p + r}
    if res["kind"] == "yes-no": return {f"chance of {res['names'][1]}": p, res["target"]: [res["names"][int(x > .5)] for x in p]}
    return {res["target"]: [res["names"][i] for i in p.argmax(1)], **{f"chance of {c}": p[:, i] for i, c in enumerate(res["names"])}}


def submission(res, rows, p, sample):
    """The file a competition asks for: the columns, order and row names of its sample file. rows: the ids of the predicted rows, p: from finish()"""
    H = list(sample); at = {str(x): i for i, x in enumerate(rows)}; idx = [at.get(x) for x in sample[H[0]]]; lost = sum(i is None for i in idx)
    if lost == len(idx) and len(idx) == len(rows): idx, lost = list(range(len(rows))), 0          # other names, the same number of rows: the same order
    if lost: raise ValueError(f"{lost} rows of the sample file ('{H[0]}') are not among the predicted ones")
    P = {k: v.tolist() if hasattr(v, "tolist") else list(v) for k, v in p.items()}; out = {H[0]: list(sample[H[0]])}; f = lambda v: [f"{v[i]:.6g}" if isinstance(v[i], float) else v[i] for i in idx]
    if len(H) == 2:
        v = [x for x in sample[H[1]] if x]; chance = res["kind"] == "yes-no" and not set(v) <= set(res["names"])               # 0.5 in the sample: a chance is asked, not yes or no
        out[H[1]] = f(P[f"chance of {res['names'][1]}"] if chance else P[res["target"]]); return out
    for h in H[1:]:
        c = [n for n in (res["names"] or []) if n == h or h.endswith("_" + n) or h == f"{res['target']}_{n}"]
        if len(c) != 1: raise ValueError(f"the sample file has a column '{h}' that is not one of the answers")
        out[h] = f(P[f"chance of {c[0]}"])
    return out


def apply(model, table):
    p = 0; k = model["kind"]
    for prep, ms in model["parts"]:
        X = prep.transform(table); p = p + sum(model["mix"][m] * ask(ms[m], X, k, m) for m in ms) / len(model["parts"])
    return finish(p, model["result"])
