"""Dense index over the passage store, and the hybrid retriever that uses it.

Design (run 20 finding: MiniLM alone is a weak finder on paraphrase/reversal, strong with BM25; run 26 measures it at
full-Wikipedia scale):
  build   encode every passage (title + text) with all-MiniLM-L6-v2 on a GPU once; store int8 vectors + per-row scale
          (5M × 384 int8 ≈ 1.9 GB) next to the BM25 index.
  rerank  BM25 top-N candidates re-scored by cosine with the question — 200 dot products, no full scan; this is what
          the chat uses on a CPU.
  scan    full dense top-k (GPU or patient CPU) for the evaluation.

    from gramlab.system.dense import DenseIndex, Hybrid
    DenseIndex.build(bm25_dir, out_dir, device="cuda")          # once
    dense = DenseIndex.load(out_dir); hyb = Hybrid(bm25, dense)
    hyb.retrieve("who discovered penicillin", k=3)
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from ..retrieval import passages_file

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _encoder(device="cpu"):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL, device=device)


class DenseIndex:
    def __init__(self, q, scale, d, meta):
        self.q, self.scale, self.d, self.meta = q, scale, d, meta           # q: int8 [N, d]; scale: float32 [N]
        self._enc = None

    def __len__(self):
        return self.q.shape[0]

    # ------------------------------------------------------------------ build / io
    @classmethod
    def build(cls, bm25_dir, out_dir, device="cpu", batch=512, max_words=90, limit=None, log=print):
        from ..retrieval import cut_words
        enc = _encoder(device)
        enc._gramlab_pool = None
        try:
            import torch
            if device.startswith("cuda") and torch.cuda.device_count() > 1:
                enc._gramlab_pool = enc.start_multi_process_pool([f"cuda:{i}" for i in range(torch.cuda.device_count())])
                log(f"encoding on {torch.cuda.device_count()} GPUs")
        except Exception as e:
            log(f"single-device encode ({type(e).__name__}: {e})")
        os.makedirs(out_dir, exist_ok=True)
        titles = json.load(open(os.path.join(bm25_dir, "titles.json"), encoding="utf-8"))
        N = len(titles) if not limit else min(limit, len(titles))
        d = enc.get_sentence_embedding_dimension() if hasattr(enc, "get_sentence_embedding_dimension") else enc.get_embedding_dimension()
        q = np.lib.format.open_memmap(os.path.join(out_dir, "q.npy"), mode="w+", dtype=np.int8, shape=(N, d))
        scale = np.zeros(N, dtype=np.float32)
        t0 = time.time(); buf, idx = [], []
        with open(passages_file(bm25_dir), encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= N:
                    break
                p = json.loads(line)
                buf.append(p["title"] + ". " + cut_words(p["text"], max_words)); idx.append(i)
                if len(buf) >= batch * 32:
                    cls._flush(enc, buf, idx, q, scale, batch); buf, idx = [], []
                    done = i + 1
                    if done % 131072 == 0:
                        log(f"  {done:,}/{N:,} encoded, {done / (time.time() - t0):.0f}/s", flush=True) if log is print else log(f"  {done:,}/{N:,} encoded")
        if buf:
            cls._flush(enc, buf, idx, q, scale, batch)
        q.flush(); np.save(os.path.join(out_dir, "scale.npy"), scale)
        if getattr(enc, "_gramlab_pool", None) is not None:
            try:
                enc.stop_multi_process_pool(enc._gramlab_pool)
            except Exception:
                pass
        meta = {"model": MODEL, "n": N, "dim": d, "max_words": max_words, "seconds": round(time.time() - t0, 1)}
        json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"))
        log(f"dense index: {N:,} × {d} int8 in {meta['seconds']}s -> {out_dir}")
        return cls.load(out_dir)

    @staticmethod
    def _flush(enc, buf, idx, q, scale, batch):
        pool = getattr(enc, "_gramlab_pool", None)
        if pool is not None:                                   # several GPUs: sentence-transformers multi-process encode
            E = enc.encode_multi_process(buf, pool, batch_size=batch, normalize_embeddings=True).astype(np.float32)
        else:
            E = enc.encode(buf, batch_size=batch, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        s = np.abs(E).max(axis=1) / 127.0 + 1e-12
        q[idx[0]: idx[-1] + 1] = np.round(E / s[:, None]).astype(np.int8)
        scale[idx[0]: idx[-1] + 1] = s

    @classmethod
    def load(cls, d, mmap=True):
        q = np.load(os.path.join(d, "q.npy"), mmap_mode="r" if mmap else None)
        scale = np.load(os.path.join(d, "scale.npy"))
        meta = json.load(open(os.path.join(d, "meta.json")))
        return cls(q, scale, q.shape[1], meta)

    # ------------------------------------------------------------------ query
    def encode(self, texts, device="cpu"):
        if self._enc is None:
            self._enc = _encoder(device)
        return self._enc.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    def score_rows(self, qvec, rows):
        """Cosine between one query vector and a small set of rows (the rerank path)."""
        rows = np.asarray(rows)
        R = self.q[rows].astype(np.float32) * self.scale[rows][:, None]
        return R @ qvec

    def scan(self, qvecs, k=10, chunk=200_000):
        """Full top-k for a batch of queries (evaluation path). Returns (scores [Q,k], ids [Q,k])."""
        Q = qvecs.shape[0]; best_s = np.full((Q, k), -1e9, dtype=np.float32); best_i = np.zeros((Q, k), dtype=np.int64)
        for a in range(0, len(self), chunk):
            b = min(a + chunk, len(self))
            S = (self.q[a:b].astype(np.float32) * self.scale[a:b][:, None]) @ qvecs.T          # [chunk, Q]
            S = S.T
            cand_s = np.concatenate([best_s, S], axis=1); cand_i = np.concatenate([best_i, np.arange(a, b)[None, :].repeat(Q, 0)], axis=1)
            top = np.argpartition(-cand_s, k - 1, axis=1)[:, :k]
            best_s = np.take_along_axis(cand_s, top, 1); best_i = np.take_along_axis(cand_i, top, 1)
        order = np.argsort(-best_s, axis=1)
        return np.take_along_axis(best_s, order, 1), np.take_along_axis(best_i, order, 1)


class Hybrid:
    """BM25 candidates → dense rerank. score = (1-w)·bm25_norm + w·cosine. Keeps the BM25 interface (retrieve/search)."""

    def __init__(self, bm25, dense: DenseIndex, n_candidates=200, weight=0.6):
        self.bm25, self.dense, self.n, self.w = bm25, dense, n_candidates, weight
        self.titles = bm25.titles

    def __len__(self):
        return len(self.bm25)

    def passage(self, i):
        return self.bm25.passage(i)

    def search(self, question, k=1):
        cands = self.bm25.search(question, self.n)
        if not cands:
            return []
        ids = np.array([i for _, i in cands]); bs = np.array([s for s, _ in cands], dtype=np.float32)
        bs = bs / (bs.max() + 1e-9)
        cs = self.dense.score_rows(self.dense.encode([question])[0], ids)
        score = (1 - self.w) * bs + self.w * cs
        order = np.argsort(-score)[:k]
        return [(float(score[j]), int(ids[j])) for j in order]

    def retrieve(self, question, k=1, max_words=None):
        from ..retrieval import cut_words
        out = []
        for s, i in self.search(question, k):
            p = self.passage(i)
            if max_words:
                p["text"] = cut_words(p["text"], max_words)
            p["score"] = round(s, 3); p["index"] = i; out.append(p)
        return out


# ---------------------------------------------------------------------- evaluation
def eval_squad_titles(bm25, dense: DenseIndex, squad_dev_path, limit=3000, device="cpu", n_candidates=200, weights=(0.3, 0.5, 0.6, 0.8), log=print):
    """Article-title recall@1/@5 for questions whose article is in the index: BM25 · dense full scan · hybrid rerank.
    SQuAD titles use underscores; the index titles use spaces."""
    import random
    from ..retrieval import clean_title
    data = json.load(open(squad_dev_path))["data"]
    tl = {clean_title(t).lower(): i for i, t in enumerate(bm25.titles)}
    qs = []
    for art in data:
        title = art["title"].replace("_", " ").lower()
        if title not in tl:
            continue
        for para in art["paragraphs"]:
            for qa in para["qas"]:
                qs.append((qa["question"], title))
    random.Random(0).shuffle(qs); qs = qs[:limit]
    log(f"{len(qs)} SQuAD-dev questions whose article is in the index")
    res = {}

    def rec(ranked_ids_fn, name):
        r1 = r5 = 0; t0 = time.time()
        for q, gold in qs:
            ids = ranked_ids_fn(q)
            ts = [clean_title(bm25.titles[i]).lower() for i in ids[:5]]
            r1 += ts[:1] == [gold]; r5 += gold in ts
        res[name] = {"r@1": round(r1 / len(qs), 3), "r@5": round(r5 / len(qs), 3), "s_per_q": round((time.time() - t0) / len(qs), 3)}
        log(f"  {name:24s} r@1 {res[name]['r@1']:.3f}  r@5 {res[name]['r@5']:.3f}  ({res[name]['s_per_q']}s/q)")

    rec(lambda q: [i for _, i in bm25.search(q, 5)], "bm25")
    # dense full scan, batched
    t0 = time.time(); Qv = dense.encode([q for q, _ in qs], device=device); _, ids = dense.scan(Qv, k=5)
    r1 = sum(clean_title(bm25.titles[ids[j, 0]]).lower() == g for j, (_, g) in enumerate(qs)); r5 = sum(g in [clean_title(bm25.titles[i]).lower() for i in ids[j]] for j, (_, g) in enumerate(qs))
    res["dense scan"] = {"r@1": round(r1 / len(qs), 3), "r@5": round(r5 / len(qs), 3), "s_per_q": round((time.time() - t0) / len(qs), 3)}
    log(f"  {'dense scan':24s} r@1 {res['dense scan']['r@1']:.3f}  r@5 {res['dense scan']['r@5']:.3f}  ({res['dense scan']['s_per_q']}s/q)")
    for w in weights:
        h = Hybrid(bm25, dense, n_candidates, w); h.dense._enc = dense._enc
        rec(lambda q: [i for _, i in h.search(q, 5)], f"hybrid w={w} n={n_candidates}")
    return res
