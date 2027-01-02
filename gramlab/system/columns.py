"""New columns for the Predict tab, made and chosen by the program.  numpy and scikit-learn only.

made from      two numbers: ratio, difference, product; a number against its group: how far from the usual value of that category;
               two categories together: how common the pair is and its usual answer (learned on other rows); the number of empty cells
chosen by      how much they say about what a quick model on the original columns still gets wrong, on rows that quick model has not seen
Everything is learned from the training rows of a part alone, so the scores stay honest."""
import numpy as np


class Maker:
    def __init__(self, kind, keep=16, seed=0): self.kind, self.keep, self.seed = kind, keep, seed

    # ---- one recipe -> one column
    def _make(self, r, X, C):
        k = r[0]
        with np.errstate(all="ignore"):
            if k == "ratio": b = X[:, r[2]]; v = X[:, r[1]] / np.where(np.abs(b) < 1e-9, np.nan, b)
            elif k == "difference": v = X[:, r[1]] / r[3] - X[:, r[2]] / r[4]
            elif k == "product": v = X[:, r[1]] * X[:, r[2]]
            elif k == "sum": v = X[:, r[1]] / r[3] + X[:, r[2]] / r[4]
            elif k == "group": m = r[3]; v = X[:, r[2]] - np.array([m.get(c, r[4]) for c in C[:, r[1]]])
            elif k == "pair count": m = r[3]; v = np.log1p(np.array([m.get(p, 0) for p in zip(C[:, r[1]], C[:, r[2]])], float))
            elif k == "pair answer": m = r[3]; v = np.array([m.get(p, r[4])[r[5]] for p in zip(C[:, r[1]], C[:, r[2]])], float)
            elif k == "empty": v = (~np.isfinite(X)).sum(1).astype(float)
        v = np.asarray(v, float); v[~np.isfinite(v)] = np.nan; return np.clip(v, -1e12, 1e12)

    def _name(self, r, N, G):
        k = r[0]
        return {"ratio": lambda: f"{N[r[1]]} / {N[r[2]]}", "difference": lambda: f"{N[r[1]]} - {N[r[2]]} (scaled)", "sum": lambda: f"{N[r[1]]} + {N[r[2]]} (scaled)", "product": lambda: f"{N[r[1]]} x {N[r[2]]}", "group": lambda: f"{N[r[2]]} against the usual for {G[r[1]]}",
                "pair count": lambda: f"{G[r[1]]} with {G[r[2]]} (how common)", "pair answer": lambda: f"{G[r[1]]} with {G[r[2]]} (usual answer{'' if r[5] == 0 else ' ' + str(r[5])})", "empty": lambda: "empty cells"}[k]()

    def fit(self, X, C, y, names, groups):
        """X: number columns, C: category columns (object), y: the answer as numbers; -> the new columns for the training rows"""
        from sklearn.ensemble import HistGradientBoostingClassifier as HC, HistGradientBoostingRegressor as HR
        from sklearn.model_selection import KFold
        n, p = X.shape; rng = np.random.default_rng(self.seed); self.recipes, self.names = [], []; K = int(y.max()) + 1 if self.kind == "classes" else 1
        if n < 150 or p + C.shape[1] < 2: return np.zeros((n, 0))
        Y = (y[:, None] == np.arange(K)).astype(float) if K > 1 else np.asarray(y, float)[:, None]; mean = Y.mean(0); part = rng.permutation(n) % 4
        # what a quick model still gets wrong, on rows it has not seen
        use = rng.permutation(n)[:6000]; codes = np.column_stack([np.unique(C[:, j].astype(str), return_inverse=True)[1] for j in range(C.shape[1])]).astype(float) if C.shape[1] else np.zeros((n, 0)); A = np.column_stack([X, codes]); left = np.zeros((n, K)); weight = np.zeros(A.shape[1])
        for a, b in KFold(3, shuffle=True, random_state=self.seed).split(use):
            a, b = use[a], use[b]; m = (HR if self.kind == "number" else HC)(max_iter=60, learning_rate=.1, max_leaf_nodes=15, random_state=self.seed)
            try: m.fit(A[a], y[a])
            except ValueError: return np.zeros((n, 0))
            if self.kind == "number": left[b, 0] = y[b] - m.predict(A[b])
            else:
                P = m.predict_proba(A[b]); Q = np.zeros((len(b), max(2, K))); Q[:, m.classes_.astype(int)] = P; left[b] = Y[b] - (Q[:, 1:2] if K == 1 else Q)
            if a is not None and weight.sum() == 0:                                 # which columns matter: mixed up one by one, a bigger miss = a more useful column
                base = (left[b] ** 2).mean(); B = b[:1500]
                for j in range(A.shape[1]):
                    Z = A[B].copy(); Z[:, j] = rng.permutation(Z[:, j]); q = m.predict(Z) if self.kind == "number" else m.predict_proba(Z)
                    if self.kind == "number": e = ((y[B] - q) ** 2).mean()
                    else: Q = np.zeros((len(B), max(2, K))); Q[:, m.classes_.astype(int)] = q; e = ((Y[B] - (Q[:, 1:2] if K == 1 else Q)) ** 2).mean()
                    weight[j] = max(0, e - (left[B] ** 2).mean()) + 1e-12
        nums = [j for j in np.argsort(-weight[:p]) if len(np.unique(X[:4000, j][np.isfinite(X[:4000, j])])) > 2][:10]; cats = [j for j in np.argsort(-weight[p:])][:5]; sd = {j: float(np.nanstd(X[:, j])) or 1. for j in nums}; R = []
        for i, a in enumerate(nums):
            for b in nums[i + 1:]:
                R += [("ratio", a, b), ("ratio", b, a), ("difference", a, b, sd[a], sd[b]), ("sum", a, b, sd[a], sd[b]), ("product", a, b)]
        for c in cats:
            v = C[:, c]; u, ix = np.unique(v.astype(str), return_inverse=True)
            for a in nums[:6]:
                x = X[:, a]; ok = np.isfinite(x); N = np.bincount(ix[ok], minlength=len(u)); S = np.bincount(ix[ok], x[ok], minlength=len(u)); g = float(x[ok].mean()) if ok.any() else 0.; R.append(("group", c, a, {k: float((s + 5 * g) / (m + 5)) for k, s, m in zip(u, S, N)}, g))
        pairs = []
        for i, a in enumerate(cats):
            for b in cats[i + 1:]:
                cnt = {}
                for q in zip(C[:, a], C[:, b]): cnt[q] = cnt.get(q, 0) + 1
                if len(cnt) <= n / 3: R.append(("pair count", a, b, cnt)); pairs.append((a, b))
        if (~np.isfinite(X)).any(): R.append(("empty",))
        made = [self._make(r, X, C) for r in R]
        for a, b in pairs:                                                          # codes from the answer: for the training rows made on the other rows
            k = list(zip(C[:, a], C[:, b])); full = self._answers(k, Y, np.ones(n, bool), mean); own = np.zeros((n, K))
            for f in range(4): m = self._answers(k, Y, part != f, mean); i = np.flatnonzero(part == f); own[i] = np.array([m.get(k[q], mean) for q in i]).reshape(-1, K)
            for c in range(K): R.append(("pair answer", a, b, full, mean, c)); made.append(own[:, c])
        if not R: return np.zeros((n, 0))
        # the tie of every candidate to what is left, as steps of ten equal groups; what a chance column would reach is taken off
        gain = np.zeros(len(R)); L = left[use] - left[use].mean(0); tot = (L ** 2).sum(0) + 1e-12
        for i, v in enumerate(made):
            x = v[use]; ok = np.isfinite(x)
            if ok.sum() < 100: continue
            e = np.unique(np.quantile(x[ok], np.linspace(0, 1, 11)[1:-1])); g = np.where(ok, np.searchsorted(e, np.where(ok, x, 0)), len(e) + 1); N = np.bincount(g, minlength=len(e) + 2); q = sum(((np.bincount(g, L[:, c], minlength=len(e) + 2) ** 2 / np.maximum(N, 1)).sum() / tot[c]) for c in range(K)) / K
            gain[i] = q - 1.0 * (len(e) + 1) / len(use)
        keep = []; had = [X[use, j] for j in nums]
        for i in np.argsort(-gain):
            if len(keep) >= self.keep or gain[i] <= 1.5 * 10 / len(use): break
            x = np.nan_to_num(made[i][use], nan=0.); r = np.argsort(np.argsort(x))
            if x.std() == 0 or any(abs(np.corrcoef(r, np.argsort(np.argsort(np.nan_to_num(h, nan=0.))))[0, 1]) > .97 for h in had): continue
            keep.append(i); had.append(made[i][use])
        self.recipes = [R[i] for i in keep]; self.names = [self._name(r, names, groups) for r in self.recipes]; return np.column_stack([made[i] for i in keep]) if keep else np.zeros((n, 0))

    @staticmethod
    def _answers(k, Y, use, mean, weight=10):
        s = {}
        for a in np.flatnonzero(use): q = s.setdefault(k[a], [0, np.zeros(Y.shape[1])]); q[0] += 1; q[1] = q[1] + Y[a]
        return {x: (t + weight * mean) / (m + weight) for x, (m, t) in s.items()}

    def transform(self, X, C): return np.column_stack([self._make(r, X, C) for r in self.recipes]) if self.recipes else np.zeros((len(X), 0))
