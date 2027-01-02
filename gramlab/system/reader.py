"""The answer reader: a small trained model (MiniLM, 8-bit) that marks the exact words in a passage that answer a question, or
says the passage has no answer. It only points at words that are there; it writes nothing.

Trained by notebooks/gramlab-answer-reader.ipynb on Kaggle. Put reader.zip into Downloads and restart: it is unpacked to
<data>/models/reader. The picker's score and the reader's score are added with the weight that was tuned in the notebook."""
import json, re, zipfile
from pathlib import Path


def folder(d): return Path(d) / "models" / "reader"


def install(d):
    """The newest reader*.zip from Downloads or the data folder, once."""
    zips = [f for p in (Path.home() / "Downloads", Path(d), Path(d) / "incoming") if p.exists() for f in p.glob("reader*.zip")]
    if not zips:
        return
    z = max(zips, key=lambda f: f.stat().st_mtime); to = folder(d); mark = to / "installed.json"
    if mark.exists() and json.loads(mark.read_text(encoding="utf-8")).get("mtime", 0) >= z.stat().st_mtime:
        return
    with zipfile.ZipFile(z) as f:
        names = f.namelist(); m = json.loads(f.read("metrics.json"))
        if m.get("kind") != "reader" or m.get("file") not in names or any("/" in n or "\\" in n or n.startswith(".") or not n.endswith((".json", ".onnx", ".txt")) for n in names):
            raise ValueError("not a reader package")
        to.mkdir(parents=True, exist_ok=True)
        for old in to.glob("*.onnx"):
            old.unlink()
        for n in names:
            (to / n).write_bytes(f.read(n))
    mark.write_text(json.dumps({"mtime": z.stat().st_mtime, "from": z.name}), encoding="utf-8"); print(f"[reader] installed from {z}: {m.get('after')}", flush=True)


class Reader:
    LONGEST = 22                                                   # words pieces in one answer

    def __init__(self, path, threads=4):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        path = Path(path); self.m = json.loads((path / "metrics.json").read_text(encoding="utf-8")); self.weight, self.sure = float(self.m.get("picker_weight", 0)), float(self.m.get("sure", 5))
        o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.log_severity_level = 3; self.s = ort.InferenceSession(str(path / self.m["file"]), o, providers=["CPUExecutionProvider"]); self.names = [i.name for i in self.s.get_inputs()]
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json")); self.tok.no_padding(); self.tok.enable_truncation(int(self.m.get("max_len", 384)), strategy="only_second")

    def read(self, question, passages, batch=8):
        """passages: [(title, text)] -> [(score against 'no answer', first letter, last letter) in `title. text`]"""
        import numpy as np
        enc = self.tok.encode_batch([(str(question), f"{t}. {x}") for t, x in passages]); order = sorted(range(len(enc)), key=lambda i: len(enc[i].ids)); out = [None] * len(enc)
        for a in range(0, len(order), batch):
            ix = order[a:a + batch]; n = max(len(enc[i].ids) for i in ix); pad = lambda f: np.array([list(getattr(enc[i], f)) + [0] * (n - len(enc[i].ids)) for i in ix], dtype=np.int64)
            feed = {"input_ids": pad("ids"), "attention_mask": pad("attention_mask"), "token_type_ids": pad("type_ids")}; S, E = self.s.run(None, {k: feed[k] for k in self.names})
            for row, i in enumerate(ix):
                ok = np.array([k for k, x in enumerate(enc[i].sequence_ids) if x == 1]); null = float(S[row][0] + E[row][0])
                if not len(ok):
                    out[i] = (-99.0, 0, 0); continue
                s, e = S[row][ok], E[row][ok]; m = len(ok); one = np.ones((m, m), bool); M = np.where(np.triu(one) & ~np.triu(one, self.LONGEST), s[:, None] + e[None, :], -1e9); x, y = divmod(int(M.argmax()), m)
                out[i] = (float(M[x, y]) - null, enc[i].offsets[ok[x]][0], enc[i].offsets[ok[y]][1])
        return out

    def answer(self, question, passages, picker_scores, chooser=None, **marks):
        """-> {score, sure, words, sentence, index} of the best passage, or None when every passage says 'no answer'. chooser: choose.py weighs the passages against each other"""
        R = self.read(question, [(t, x) for t, x in passages])
        if not R: return None
        S = list(chooser.scores(question, passages, R, picker_scores, self.weight, **marks)) if chooser else [r[0] + self.weight * p for r, p in zip(R, picker_scores)]
        i = max(range(len(S)), key=lambda k: S[k]); best = (float(S[i]), R[i][0], i, R[i][1], R[i][2])
        if best[1] < -4:
            return None
        tot, sc, i, a, b = best; t, x = passages[i]; full = f"{t}. {x}"; words = full[a:b].strip(" ,.;:"); head = len(t) + 2
        starts = [head] + [m.end() for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])", full) if m.end() > head]; lo = max([s for s in starts if s <= max(a, head)] or [head]); hi = min([s for s in starts if s > lo and s >= b] or [len(full)])
        return {"score": tot, "sure": tot >= (getattr(self, "sure_chosen", chooser.SURE) if chooser else self.sure), "words": words, "sentence": full[lo:hi].strip(), "index": i}


def load(d):
    try:
        try:
            install(d)
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as e:
            print(f"[reader] package not used: {e}", flush=True)
        if not (folder(d) / "metrics.json").exists():
            return None
        r = Reader(folder(d)); r.read("who wrote it", [("A book", "The book was written by Nora Hill in 1920.")]); return r
    except Exception as e:
        print(f"[reader] not loaded: {type(e).__name__}: {e}", flush=True); return None
