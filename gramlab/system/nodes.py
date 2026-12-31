"""Nodes: a predictor for tables in which effects depend on conditions. numpy + scipy, CPU only, one file (runs on Kaggle as it is).

Taras's plan (2026-12-30), part by part:
  varying-coefficient regression   the effect of a column is not one number; it changes from node to node
  conditional gating               a node applies where a condition holds ("age over 60"); the border may be soft
  residual analysis                every node is placed where the model so far is most wrong, and learns only what is left over
  hierarchical inheritance         a child node starts from its parent's effects and learns the difference, held back towards zero
  dynamic feature selection        every node picks its own few columns, those tied to what is still unexplained there

Built by boosting: many small steps, stopped when rows kept aside no longer improve. kind: 'number', 'yes-no' or 'classes'.
"""
import numpy as np
from scipy import sparse

BINS = 32


def sigmoid(x): return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


def softmax(F):
    E = np.exp(F - F.max(1, keepdims=True)); return E / E.sum(1, keepdims=True)


class Nodes:
    def __init__(self, kind="number", rounds=600, rate=0.1, depth=(2, 3, 4), columns=3, soft=(0.0, .1, .3, .6), hold=8.0, patience=40, sample=0.8, search_rows=20000, seed=0, base=True, budget=None):
        self.kind, self.rounds, self.rate, self.depth, self.columns, self.soft, self.hold, self.patience = kind, rounds, rate, depth, columns, soft, hold, patience
        self.sample, self.search_rows, self.seed, self.base, self.budget = sample, search_rows, seed, base, budget

    # ---- columns
    def _learn_columns(self, X):
        self.edges, self.mid, self.scale, self.lo, self.hi, self.log = [], [], [], [], [], []
        for j in range(X.shape[1]):
            v = X[:, j]; v = v[np.isfinite(v)]
            if not len(v): v = np.zeros(1)
            u = np.unique(v)
            e = (u[1:] + u[:-1]) / 2 if len(u) < BINS - 1 else np.unique(np.quantile(v, np.linspace(0, 1, BINS)[1:-1]))
            self.edges.append(e); lo, hi = np.quantile(v, (.005, .995)) if len(u) > 10 else (u[0], u[-1]); c = np.clip(v, lo, hi); s = c.std()
            skew = abs(((c - c.mean()) ** 3).mean()) / s ** 3 if s > 0 else 0; lg = skew > 2 and len(u) > 10
            if lg: c = np.sign(c - np.median(v)) * np.log1p(np.abs(c - np.median(v)) / (np.median(np.abs(v - np.median(v))) + 1e-9 * (1 + abs(hi)) + (s if np.median(np.abs(v - np.median(v))) == 0 else 0)))
            m0 = np.median(v); d0 = np.median(np.abs(v - m0)) + 1e-9 * (1 + abs(hi)) + (s if np.median(np.abs(v - m0)) == 0 else 0)
            self.log.append((m0, d0) if lg else None); self.lo.append(lo); self.hi.append(hi); self.mid.append(c.mean()); self.scale.append(c.std() or 1.0)

    def _columns(self, X):
        n, p = X.shape; Z, B = np.zeros((n, p)), np.zeros((n, p), np.int32)
        for j in range(p):
            v = X[:, j]; ok = np.isfinite(v); c = np.clip(np.where(ok, v, 0), self.lo[j], self.hi[j])
            if self.log[j]: m0, d0 = self.log[j]; c = np.sign(c - m0) * np.log1p(np.abs(c - m0) / d0)
            Z[:, j] = np.where(ok, (c - self.mid[j]) / self.scale[j], 0); B[:, j] = np.where(ok, 1 + np.searchsorted(self.edges[j], np.where(ok, v, 0), side="left"), 0)      # 0: missing
        return Z, B

    # ---- the loss
    def _push(self, F, y):
        """what is left over (r) and how firmly it is known (h)"""
        if self.kind == "number": return y - F, np.ones(len(F))
        if self.kind == "yes-no": p = sigmoid(F[:, 0]); return (y[:, 0] - p)[:, None], np.maximum(p * (1 - p), 1e-4)
        P = softmax(F); return y - P, np.maximum((P * (1 - P)).mean(1), 1e-4)

    def _loss(self, F, y):
        if self.kind == "number": return float(((y - F) ** 2).mean())
        if self.kind == "yes-no": f = F[:, 0]; return float((np.logaddexp(0, f) - y[:, 0] * f).mean())
        return float(-np.log(np.maximum(softmax(F)[y > 0], 1e-12)).mean())

    # ---- one node
    def _gate(self, B, Z, j, b, soft):
        """how much each row belongs to the upper side"""
        hard = (B[:, j] > b).astype(float)
        if not soft or b == 0 or len(self.edges[j]) < 8: return hard
        t = self.edges[j][b - 1]; m = np.clip(t, self.lo[j], self.hi[j])
        if self.log[j]: m0, d0 = self.log[j]; m = np.sign(m - m0) * np.log1p(abs(m - m0) / d0)
        return np.where(B[:, j] == 0, 0, sigmoid((Z[:, j] - (m - self.mid[j]) / self.scale[j]) / soft))

    def _grow(self, Z, B, H, r, h, mem, level, out, path, soft):
        w = mem * h; n, p = Z.shape
        if w.sum() < 2 * self.least or level == 0: return
        # dynamic selection: the columns tied most to what is still unexplained here
        k = min(self.columns, p)
        if k:
            s = np.sqrt(((Z.T @ (mem[:, None] * r)) ** 2).sum(1) / (Z.T ** 2 @ w + self.hold)); o = np.argsort(-s); S = list(o[:max(1, k - 1)])
            rest = [j for j in o[max(1, k - 1):max(1, k - 1) + 6]]
            if len(S) < k and rest: S.append(rest[self.g.integers(len(rest))])
        else: S = []
        D = np.column_stack([np.ones(n)] + [Z[:, j] for j in S]); m, K = D.shape[1], r.shape[1]; L = np.diag([1.0] + [self.hold] * (m - 1)) * self.weight
        iu = np.triu_indices(m); W = np.column_stack([D[:, iu[0]] * D[:, iu[1]] * w[:, None]] + [D * (mem * r[:, q])[:, None] for q in range(K)] + [w])
        rows = np.flatnonzero(mem > 1e-3)
        if len(rows) > self.search_rows: rows = self.g.choice(rows, self.search_rows, replace=False)
        use = H if len(rows) > .6 * n else H[rows]; T = np.asarray(use.T @ (W if len(rows) > .6 * n else W[rows])).reshape(p, BINS + 1, -1) * (1 if len(rows) > .6 * n else mem.sum() / max(mem[rows].sum(), 1e-9))
        low = np.cumsum(T, 1)[:, :-1]; total = T.sum(1)[:, None]; up = total - low
        def worth(Q):
            A = np.zeros(Q.shape[:2] + (m, m)); A[..., iu[0], iu[1]] = Q[..., :len(iu[0])]; A[..., iu[1], iu[0]] = Q[..., :len(iu[0])]; c = Q[..., len(iu[0]):-1].reshape(Q.shape[:2] + (K, m))
            return np.einsum("abkm,abmk->ab", c, np.linalg.solve(A + L, np.swapaxes(c, -1, -2)))
        gain = worth(low) + worth(up); gain[(low[..., -1] < self.least) | (up[..., -1] < self.least)] = -np.inf
        gain = np.where(self.allowed[:, None], gain, -np.inf); j, b = np.unravel_index(np.argmax(gain), gain.shape); whole = worth(total)[0, 0]
        if not np.isfinite(gain[j, b]) or gain[j, b] - whole < 1e-9: return
        side = self._gate(B, Z, j, b, soft)
        for up_side in (0, 1):
            mm = mem * (side if up_side else 1 - side); ww = mm * h
            c = np.linalg.solve(D.T @ (D * ww[:, None]) + L, D.T @ (mm[:, None] * r)); node = path + [(int(j), int(b), up_side)]
            out.append((node, [int(x) for x in S], c, float(gain[j, b] - whole))); self._grow(Z, B, H, r - h[:, None] * (D @ c), h, mm, level - 1, out, node, soft)

    def _add(self, tree, Z, B):
        soft, tree = tree
        F = np.zeros((len(Z), self.K)); seen = {(): np.ones(len(Z))}
        for path, S, c, _ in tree:
            key = tuple(path)
            if key not in seen:
                j, b, u = path[-1]; s = self._gate(B, Z, j, b, soft); seen[key] = seen[tuple(path[:-1])] * (s if u else 1 - s)
            F += seen[key][:, None] * (c[0] + (Z[:, S] @ c[1:] if S else 0))
        return F

    # ---- learning
    def _ridge(self, Z, y, a):
        """the global effects every node starts from"""
        n, p = Z.shape; D = np.column_stack([np.ones(n), Z]); C = np.zeros((p + 1, self.K)); R = np.eye(p + 1) * a; R[0, 0] = 1e-6 * n
        if self.kind == "number": r, h = self._push(D @ C + self.start, y); return np.linalg.solve(D.T @ D + R, D.T @ r)
        cost = lambda C: self._loss(D @ C + self.start, y) * n + .5 * float((np.diag(R)[:, None] * C * C).sum()); now = cost(C)
        for _ in range(12 if self.kind == "yes-no" else 40):
            r, h = self._push(D @ C + self.start, y)
            if self.kind == "classes": P = softmax(D @ C + self.start); h = np.maximum((P * (1 - P)).max(1), 1e-3)         # one firmness for all classes: the largest, so a step is never too long by much
            step = np.linalg.solve(D.T @ (D * h[:, None]) + R, D.T @ r - R @ C); k = 1.0
            while k > .05 and (new := cost(C + k * step)) > now: k /= 2
            if k <= .05 or now - new < 1e-5 * n: C = C + k * step if k > .05 else C; break
            C, now = C + k * step, new
        return C

    def fit(self, X, y, aside=None):
        import time
        t0 = time.time(); X = np.asarray(X, float); self.g = np.random.default_rng(self.seed); n = len(X)
        if self.kind == "classes": self.names = np.unique(y); Y = (np.asarray(y)[:, None] == self.names[None]).astype(float)
        elif self.kind == "yes-no": Y = np.asarray(y, float)[:, None]
        else: self.ym, self.ys = float(np.mean(y)), float(np.std(y)) or 1.0; Y = ((np.asarray(y, float) - self.ym) / self.ys)[:, None]
        self.K = Y.shape[1]; self.start = np.zeros(self.K) if self.kind == "number" else np.array([np.log((Y.mean() + 1e-3) / (1 - Y.mean() + 1e-3))]) if self.kind == "yes-no" else np.log(Y.mean(0) + 1e-6)
        if aside is None:
            strata = Y.argmax(1) if self.kind == "classes" else Y[:, 0] if self.kind == "yes-no" else np.argsort(np.argsort(Y[:, 0])) * 10 // n; aside = np.zeros(n, bool)
            for v in np.unique(strata):
                i = self.g.permutation(np.flatnonzero(strata == v)); aside[i[:int(round(len(i) * .15))]] = True
        a, b = ~aside, aside; self._learn_columns(X[a]); Z, B = self._columns(X); Za, Ba, Ya, Zb, Bb, Yb = Z[a], B[a], Y[a], Z[b], B[b], Y[b]; na, p = Za.shape
        self.weight = 1.0 if self.kind == "number" else .25; self.least = max(5, na / 400) * (1 if self.kind == "number" else .15); self.C = np.zeros((p + 1, self.K)); best = self._loss(np.tile(self.start, (len(Yb), 1)), Yb)
        if self.base:
            for lam in (1, 10, 100, 1000):
                C = self._ridge(Za, Ya, lam); q = self._loss(self.start + C[0] + Zb @ C[1:], Yb)
                if q < best: best, self.C = q, C
        H = sparse.csr_matrix((np.ones(na * p), (Ba + np.arange(p) * (BINS + 1)).ravel(), np.arange(0, na * p + 1, p)), shape=(na, p * (BINS + 1)))
        Fa, Fb = self.start + self.C[0] + Za @ self.C[1:], self.start + self.C[0] + Zb @ self.C[1:]; self.trees, keep = [], 0
        for t in range(self.rounds):
            r, h = self._push(Fa, Ya); mem = (self.g.random(na) < self.sample).astype(float); self.allowed = self.g.random(p) < max(.5, min(1, 6 / p)); self.allowed[self.g.integers(p)] = True
            pick = lambda v: v[self.g.integers(len(v))] if isinstance(v, (tuple, list)) else v; nodes, soft = [], pick(self.soft); self._grow(Za, Ba, H, r, h, mem, pick(self.depth), nodes, [], soft)
            if not nodes: break
            tree = (soft, nodes); self.trees.append(tree); Fa += self.rate * self._add(tree, Za, Ba); Fb += self.rate * self._add(tree, Zb, Bb); q = self._loss(Fb, Yb)
            if q < best - 1e-7: best, keep = q, t + 1
            elif t + 1 - keep >= self.patience or self.budget and time.time() - t0 > self.budget: break
        self.trees = self.trees[:keep]; self.aside_loss = best; return self

    def raw(self, X):
        Z, B = self._columns(np.asarray(X, float)); F = self.start + self.C[0] + Z @ self.C[1:]
        for tree in self.trees: F = F + self.rate * self._add(tree, Z, B)
        return F

    def predict(self, X):
        """number: the value; yes-no: the chance of yes; classes: a chance for each class"""
        F = self.raw(X); return F[:, 0] * self.ys + self.ym if self.kind == "number" else sigmoid(F[:, 0]) if self.kind == "yes-no" else softmax(F)
