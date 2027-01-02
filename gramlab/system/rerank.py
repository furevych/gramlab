"""The article picker: a small trained model that reads the question and a passage together and says how well the passage
answers it. Trained on Kaggle (notebooks/gramlab-article-picker.ipynb) from gramlab's own search results; it only orders
passages, it never writes text. Lives in <data>/models/reranker/. Without the files or without onnxruntime the app works
as before."""
import json, re, subprocess, sys, zipfile
from pathlib import Path

ALLOWED = {"model.int8.onnx", "model.onnx", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt", "config.json", "metrics.json", "README.md"}


def folder(d):
    return Path(d) / "models" / "reranker"


def newest_zip(d):
    """reranker.zip as Kaggle delivers it: in the data folder or in Downloads."""
    places = [Path(d), Path(d) / "incoming", Path.home() / "Downloads"]
    found = [f for p in places if p.is_dir() for f in p.glob("reranker*.zip")]
    return max(found, key=lambda f: f.stat().st_mtime, default=None)


def install(d, z):
    """Unpack only the files we know, and only a model that beat its starting point on unseen questions."""
    with zipfile.ZipFile(z) as f:
        infos = [i for i in f.infolist() if i.filename in ALLOWED]
        names = {i.filename for i in infos}
        if "metrics.json" not in names or "tokenizer.json" not in names or not names & {"model.int8.onnx", "model.onnx"} or sum(i.file_size for i in infos) > 500_000_000:
            raise ValueError(f"{Path(z).name} is not an article picker")
        m = json.loads(f.read("metrics.json"))
        if not m.get("clearly_better"):
            raise ValueError("this model was not better than the original on unseen questions")
        to = folder(d); to.mkdir(parents=True, exist_ok=True)
        for i in infos:
            (to / i.filename).write_bytes(f.read(i.filename))
    (to / "installed.json").write_text(json.dumps({"from": str(z), "mtime": Path(z).stat().st_mtime}), encoding="utf-8")
    return m


def libraries():
    try:
        import onnxruntime, tokenizers  # noqa: F401
        return True
    except ImportError:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "onnxruntime", "tokenizers"], capture_output=True, text=True, timeout=900)
        if r.returncode:
            print(f"[picker] onnxruntime could not be installed: {r.stderr[-300:]}", flush=True); return False
    try:
        import onnxruntime, tokenizers  # noqa: F401
        return True
    except ImportError as e:
        print(f"[picker] {e}", flush=True); return False


class Picker:
    def __init__(self, path, threads=4):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        path = Path(path); self.metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.log_severity_level = 3
        self.s = ort.InferenceSession(str(path / self.metrics.get("file", "model.int8.onnx")), o, providers=["CPUExecutionProvider"])
        self.names = [i.name for i in self.s.get_inputs()]
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json")); self.tok.no_padding()
        self.tok.enable_truncation(int(self.metrics.get("max_len", 256)), strategy="only_second")

    def scores(self, question, passages, batch=10):
        """passages: [(title, text)] → one number each, higher = answers the question better (same input as in training)."""
        import numpy as np
        enc = self.tok.encode_batch([(str(question), f"{t}. " + re.sub(r"\s+", " ", x).strip()[:700]) for t, x in passages])
        order = sorted(range(len(enc)), key=lambda i: len(enc[i].ids)); out = np.zeros(len(enc))
        for a in range(0, len(order), batch):                      # similar lengths together: less padding, faster
            ix = order[a:a + batch]; n = max(len(enc[i].ids) for i in ix)
            pad = lambda f: np.array([list(getattr(enc[i], f)) + [0] * (n - len(enc[i].ids)) for i in ix], dtype=np.int64)
            feed = {"input_ids": pad("ids"), "attention_mask": pad("attention_mask"), "token_type_ids": pad("type_ids")}
            out[ix] = self.s.run(None, {k: feed[k] for k in self.names})[0].reshape(-1)
        return out.tolist()


KERNEL, FILE = "tarasfur/gramlab-picker-2", "reranker-L6.zip"


def label(p):
    """for the exam: '' for the picker of 2026-12-26, a name for one taught by a large model"""
    m = getattr(p, "metrics", None) or {}; return f"taught picker {m['questions'] // 1000}k" if m.get("teacher") else ""


def fetch(d, run=None, kernel=KERNEL, file=FILE):
    """Bring the picker from Kaggle with this computer's own sign-in; the one in use is kept in models/reranker-old. -> its metrics"""
    import shutil
    from .gate import Gate
    tmp = Path(d) / "incoming" / "picker"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True); code, out = (run or Gate._cli)("kernels", "output", kernel, "-p", str(tmp))
    z = next(iter(tmp.rglob(file)), None)
    if code or z is None: raise ValueError(f"the picker could not be fetched: {out.strip()[-200:]}")
    now, old = folder(d), folder(d).with_name("reranker-old")
    if now.exists() and not old.exists(): shutil.copytree(now, old)
    m = install(d, z); shutil.rmtree(tmp, ignore_errors=True); return m


def back(d):
    """the former picker again"""
    import shutil
    now, old = folder(d), folder(d).with_name("reranker-old")
    if not old.exists(): raise ValueError("there is no former picker")
    for f in old.iterdir(): shutil.copy2(f, now / f.name)


def load(d):
    """The picker, or None. A newer reranker.zip in Downloads replaces the installed one."""
    try:
        to = folder(d); z = newest_zip(d); had = to / "installed.json"
        if z is not None and (not had.exists() or json.loads(had.read_text(encoding="utf-8")).get("mtime", 0) < z.stat().st_mtime):
            try:
                m = install(d, z); print(f"[picker] installed from {z}: gain {m.get('mrr_gain')}", flush=True)
            except Exception as e:
                print(f"[picker] {z.name} not used: {e}", flush=True)
        if not (to / "metrics.json").exists() or not libraries():
            return None
        p = Picker(to); p.scores("what is inflation", [("Inflation", "Inflation is a rise in prices."), ("Horse", "The horse is a mammal.")]); return p
    except Exception as e:
        print(f"[picker] not loaded: {type(e).__name__}: {e}", flush=True); return None
