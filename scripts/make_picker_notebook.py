import nbformat as nbf
nb=nbf.v4.new_notebook(); C=[]
md=lambda t:C.append(nbf.v4.new_markdown_cell(t)); code=lambda t:C.append(nbf.v4.new_code_cell(t.strip('\n')))
md("""# Article picker: fine-tuning a small reranker
A search engine finds 20 passages for a question. This notebook teaches a small model to put the passage that holds the answer first.

**Before you run:** Settings on the right → Accelerator **GPU T4**, Internet **On**. Add the dataset that contains `candidates.jsonl`. Then **Run All**.

**Starting model:** [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), about 91 MB, licence [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Its model card says it was trained on MS MARCO, a dataset with its own terms, so check those before any commercial use.""")
md("## 1. Setup\nInstalls two tools for the export and fixes the random seed, so a second run gives nearly the same result.")
code('''
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime", "onnxscript"], check=False)

import glob, json, math, os, random, re, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SEED = 7
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

MODEL = os.environ.get("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2")
IN    = os.environ.get("RERANK_INPUT", "/kaggle/input")
OUT   = os.environ.get("RERANK_OUTPUT", "/kaggle/working")
MAX_LEN, QUESTIONS_PER_BATCH, NEGATIVES = 256, 16, 7
LEARNING_RATE, MAX_EPOCHS, PATIENCE = 2e-5, 4, 2

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, "| torch", torch.__version__)
if device == "cpu":
    print("WARNING: no GPU. Turn on Accelerator > GPU T4, or this will be very slow.")
''')
md("## 2. Load the data\nEach line is one real question with its search results. `label` is 1 when the passage contains the known answer.")
code('''
files = sorted(glob.glob(os.path.join(IN, "**", "candidates*.jsonl"), recursive=True))
assert files, f"candidates.jsonl was not found under {IN}. Add your dataset with 'Add Input'."
print("reading", files[0])
rows = []
with open(files[0], encoding="utf-8") as f:
    for line in f:
        try:
            r = json.loads(line)
        except ValueError:
            continue                                   # a line cut off by a power loss
        labels = [c["label"] for c in r["candidates"]]
        if any(labels) and not all(labels):
            rows.append(r)

key = lambda r: re.sub(r"\\W+", " ", r["question"].lower()).strip()
exam = [r for r in rows if r["split"] == "holdout"]    # the loop's own test questions, never trained on
exam_keys = {key(r) for r in exam}
pool, seen = [], set()
for r in rows:
    if r["split"] == "train" and key(r) not in exam_keys and key(r) not in seen:
        seen.add(key(r)); pool.append(r)
random.Random(SEED).shuffle(pool)
a, b = int(0.8 * len(pool)), int(0.9 * len(pool))
train, valid, test = pool[:a], pool[a:b], pool[b:]
assert not ({key(r) for r in train} & {key(r) for r in valid + test + exam}), "a question is in two parts"
print(f"questions: train {len(train)}, validation {len(valid)}, test {len(test)}, exam {len(exam)}")
if len(train) < 1000:
    print("NOTE: fewer than 1,000 training questions. Treat the result as a trial run.")
''')
md("## 3. Check for shortcuts\nIf a silly rule such as 'take the longest text' scored high, the model could learn the rule instead of the meaning. It should be far below the search engine.")
code('''
def summary(rows, order):
    """order(row) -> scores; returns first-place accuracy, MRR and the share of good-above-bad pairs."""
    hit, mrr, pair, n_pair = 0, 0.0, 0.0, 0
    for r in rows:
        s = np.asarray(order(r), dtype=float); y = np.array([c["label"] for c in r["candidates"]])
        ranked = y[np.argsort(-s, kind="stable")]
        first = int(np.argmax(ranked)); hit += first == 0; mrr += 1 / (first + 1)
        good, bad = s[y == 1], s[y == 0]
        pair += (good[:, None] > bad[None, :]).sum() + 0.5 * (good[:, None] == bad[None, :]).sum(); n_pair += len(good) * len(bad)
    n = max(1, len(rows))
    return {"first_place": round(hit / n, 4), "mrr_at_20": round(mrr / n, 4), "good_above_bad": round(float(pair) / max(1, n_pair), 4), "questions": len(rows)}

baseline = {"search engine": summary(test, lambda r: [c["bm25"] for c in r["candidates"]]),
            "longest text": summary(test, lambda r: [len(c["text"]) for c in r["candidates"]])}
for k, v in baseline.items():
    print(f"{k:15s}", v)
''')
md("## 4. The original model's score\nThis is the number to beat.")
code('''
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=1).to(device)
passage = lambda c: f"{c['title']}. {c['text']}"

sample_ids = [i for r in test[:50] for c in r["candidates"][:3] for i in tok(passage(c), truncation=True, max_length=MAX_LEN)["input_ids"]]
unknown = sum(i == tok.unk_token_id for i in sample_ids) / max(1, len(sample_ids))
print(f"words the model cannot read: {unknown:.1%}")
assert unknown < 0.05, "the tokenizer did not load correctly"

def encode(questions, passages):
    return tok(questions, passages, truncation="only_second", max_length=MAX_LEN, padding=True, return_tensors="pt")

@torch.no_grad()
def score_rows(m, rows, batch=256):
    m.eval(); q, p, sizes = [], [], []
    for r in rows:
        q += [r["question"]] * len(r["candidates"]); p += [passage(c) for c in r["candidates"]]; sizes.append(len(r["candidates"]))
    out = []
    for i in range(0, len(q), batch):
        enc = encode(q[i:i + batch], p[i:i + batch]).to(device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            out.append(m(**enc).logits.squeeze(-1).float().cpu().numpy())
    flat = np.concatenate(out) if out else np.array([]); cut = np.cumsum([0] + sizes)
    return {r["id"]: flat[cut[i]:cut[i + 1]] for i, r in enumerate(rows)}

def evaluate(m, rows):
    s = score_rows(m, rows)
    return summary(rows, lambda r: s[r["id"]])

before = {"validation": evaluate(model, valid), "test": evaluate(model, test), "exam": evaluate(model, exam)}
for k, v in before.items():
    print(f"original, {k:11s}", v)
''')
md("## 5. Training\nFor each question the model sees one good passage among several bad ones and learns to give the good one the highest score. One bad passage comes from a different question; any passage that contains the answer is skipped.")
code('''
norm = lambda s: " " + re.sub(r"\\s+", " ", re.sub(r"[^\\w\\s]", " ", str(s).lower())).strip() + " "
has_answer = lambda text, answers: any(norm(x).strip() and norm(x) in norm(text) for x in answers)

def group(r, rnd):
    good = [c for c in r["candidates"] if c["label"]]; bad = [c for c in r["candidates"] if not c["label"]]
    picked = [rnd.choice(good)] + rnd.sample(bad, min(NEGATIVES - 1, len(bad)))
    for _ in range(50):
        if len(picked) >= NEGATIVES + 1:
            break
        other = rnd.choice(train)
        c = rnd.choice(other["candidates"])
        if other is not r and not has_answer(passage(c), r["answer"]):
            picked.append(c)
    return picked

steps_per_epoch = max(1, math.ceil(len(train) / QUESTIONS_PER_BATCH)); total = steps_per_epoch * MAX_EPOCHS
opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(1, 0.1 * total), max(0.0, (total - s) / max(1, 0.9 * total))))
scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
best = {"mrr": before["validation"]["mrr_at_20"], "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, "epoch": 0}
bad_checks, history, stop, t0 = 0, [], False, time.time()

for epoch in range(1, MAX_EPOCHS + 1):
    rnd = random.Random(SEED + epoch); order = train[:]; rnd.shuffle(order); losses = []
    half = max(1, steps_per_epoch // 2)
    for step in range(steps_per_epoch):
        model.train()
        chunk = order[step * QUESTIONS_PER_BATCH:(step + 1) * QUESTIONS_PER_BATCH]
        groups = [g for g in ((r, group(r, rnd)) for r in chunk) if len(g[1]) == NEGATIVES + 1]
        if not groups:
            continue
        q = [r["question"] for r, g in groups for _ in g]; p = [passage(c) for _, g in groups for c in g]
        enc = encode(q, p).to(device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            scores = model(**enc).logits.view(len(groups), NEGATIVES + 1)
        loss = F.cross_entropy(scores.float(), torch.zeros(len(groups), dtype=torch.long, device=device))
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step(); losses.append(loss.item())
        if step + 1 in (half, steps_per_epoch) and (step + 1 == steps_per_epoch or steps_per_epoch >= 20):
            v = evaluate(model, valid); history.append({"epoch": round(epoch - 1 + (step + 1) / steps_per_epoch, 2), "loss": round(float(np.mean(losses)), 4), **v})
            print(f"epoch {history[-1]['epoch']:4}: loss {history[-1]['loss']:.3f} | validation MRR {v['mrr_at_20']:.4f}, first place {v['first_place']:.4f} | {time.time() - t0:.0f} s")
            if v["mrr_at_20"] > best["mrr"] + 1e-4:
                best = {"mrr": v["mrr_at_20"], "state": {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}, "epoch": history[-1]["epoch"]}; bad_checks = 0
            else:
                bad_checks += 1
                if bad_checks >= PATIENCE:
                    print("validation stopped improving: stopping early"); stop = True; break
    if stop:
        break
model.load_state_dict(best["state"]); model.to(device)
print("best checkpoint: epoch", best["epoch"], "(0 = the original model)")
''')
md("## 6. Result\nCompares before and after on questions the model never saw. The range shows how much of the difference could be luck.")
code('''
after = {"test": evaluate(model, test), "exam": evaluate(model, exam)}
orig = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=1).to(device)
unseen = test + exam
s0, s1 = score_rows(orig, unseen), score_rows(model, unseen); del orig
def rr(s, r):
    y = np.array([c["label"] for c in r["candidates"]])[np.argsort(-s[r["id"]], kind="stable")]
    return 1 / (int(np.argmax(y)) + 1)
diff = np.array([rr(s1, r) - rr(s0, r) for r in unseen]); g = np.random.default_rng(SEED)
boot = [diff[g.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
gain, low, high = float(diff.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
better = low > 0

print(f"{'':22s}{'first place':>12s}{'MRR@20':>9s}{'good>bad':>10s}")
for name, m in (("search engine, test", baseline["search engine"]), ("original, test", before["test"]), ("trained, test", after["test"]), ("original, exam", before["exam"]), ("trained, exam", after["exam"])):
    print(f"{name:22s}{m['first_place']:12.4f}{m['mrr_at_20']:9.4f}{m['good_above_bad']:10.4f}")
print(f"\\nMRR gain on {len(unseen)} unseen questions: {gain:+.4f} (95% range {low:+.4f} to {high:+.4f})")
print("RESULT: the trained model IS BETTER than the original." if better else "RESULT: the trained model is NOT clearly better than the original. Use the original, or collect more data.")
''')
md("## 7. Small version for a laptop\nExports the model to ONNX, compresses it to 8-bit numbers, checks that it still ranks the same way, and measures the speed on the processor.")
code('''
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

model.eval().cpu().float()
if hasattr(model, "set_attn_implementation"):
    model.set_attn_implementation("eager")            # the simplest form of the network exports most reliably
sample = dict(encode(["what is inflation"] * 2, ["Inflation is a rise in prices.", "The horse is a mammal."]))
names = list(sample); full, small = os.path.join(OUT, "model.onnx"), os.path.join(OUT, "model.int8.onnx")

class Scores(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, *xs): return self.m(**dict(zip(names, xs))).logits

axes = {n: {0: "batch", 1: "tokens"} for n in names} | {"scores": {0: "batch"}}
kw = dict(input_names=names, output_names=["scores"], dynamic_axes=axes, opset_version=17, do_constant_folding=True)
try:
    torch.onnx.export(Scores(model), tuple(sample[n] for n in names), full, dynamo=False, **kw)
except TypeError:                                      # older torch has no 'dynamo' option
    torch.onnx.export(Scores(model), tuple(sample[n] for n in names), full, **kw)
model.eval()                                           # the exporter leaves the model in training mode
quantize_dynamic(full, small, weight_type=QuantType.QInt8)

# the exported model must give the same numbers as the trained one, for short and long inputs alike
fs = ort.InferenceSession(full, providers=["CPUExecutionProvider"]); worst = 0.0
for r in unseen[:12]:
    for k in (1, 3, len(r["candidates"])):
        cs = r["candidates"][:k]; enc = encode([r["question"]] * k, [passage(c) for c in cs])
        with torch.no_grad():
            t = model(**enc).logits.numpy().ravel()
        worst = max(worst, float(np.abs(t - fs.run(None, {n: enc[n].numpy() for n in names})[0].ravel()).max()))
print(f"largest difference between the trained and the exported model: {worst:.5f}")
assert worst < 0.01, "the export is not faithful; send me this output"

so = ort.SessionOptions(); so.intra_op_num_threads = min(4, os.cpu_count() or 1)
sess = ort.InferenceSession(small, so, providers=["CPUExecutionProvider"])
def onnx_scores(r):
    enc = encode([r["question"]] * len(r["candidates"]), [passage(c) for c in r["candidates"]])
    return sess.run(None, {n: enc[n].numpy() for n in names})[0].ravel()

check = unseen[:150]
int8 = summary(check, onnx_scores); same = summary(check, lambda r: s1[r["id"]])
twenty = [r for r in unseen if len(r["candidates"]) == 20][:30] or unseen[:30]
onnx_scores(twenty[0]); times = []
for r in twenty:
    t = time.perf_counter(); onnx_scores(r); times.append(1000 * (time.perf_counter() - t))
size_mb, ms = round(os.path.getsize(small) / 1e6, 1), round(float(np.median(times)), 1)
print(f"8-bit model: {size_mb} MB, {ms} ms for about 20 passages on this processor")
print(f"MRR on {len(check)} questions: full model {same['mrr_at_20']}, 8-bit {int8['mrr_at_20']}")
use_small = same["mrr_at_20"] - int8["mrr_at_20"] <= 0.01
if not use_small:
    print("The 8-bit version ranks noticeably worse, so the full-size model goes into the download instead.")
''')
md("## 8. Save everything\nWrites the model, tokenizer, scores and a short README, and packs them into one file to download.")
code('''
import shutil, zipfile
save = os.path.join(OUT, "reranker"); shutil.rmtree(save, ignore_errors=True); os.makedirs(save)
model.save_pretrained(save); tok.save_pretrained(save)
shutil.move(small, os.path.join(save, "model.int8.onnx")); shutil.move(full, os.path.join(save, "model.onnx"))
metrics = {"base_model": MODEL, "base_licence": "Apache-2.0", "seed": SEED, "sizes": {"train": len(train), "validation": len(valid), "test": len(test), "exam": len(exam)},
           "baseline_test": baseline, "before": before, "after": after, "best_epoch": best["epoch"], "history": history,
           "mrr_gain": round(gain, 4), "mrr_gain_95": [round(low, 4), round(high, 4)], "clearly_better": bool(better),
           "int8": {"mb": size_mb, "ms_per_20_passages": ms, "mrr_check": int8["mrr_at_20"], "full_mrr_check": same["mrr_at_20"]}, "max_len": MAX_LEN, "inputs": names, "file": "model.int8.onnx" if use_small else "model.onnx"}
json.dump(metrics, open(os.path.join(save, "metrics.json"), "w"), indent=1)
with open(os.path.join(save, "README.md"), "w") as f:
    f.write(f"# Article picker\\n\\nFine-tuned from {MODEL} (Apache-2.0) on {len(train)} questions.\\n\\n"
            f"MRR@20 on unseen questions: {before['test']['mrr_at_20']} before, {after['test']['mrr_at_20']} after (test); "
            f"{before['exam']['mrr_at_20']} before, {after['exam']['mrr_at_20']} after (exam).\\nClearly better than the original: {better}.\\n\\n"
            "Input: question + 'title. text', up to 256 tokens. Output: one score, higher is better.\\n"
            "Questions come from Google's Natural Questions (NQ-open), passages mostly from Wikipedia (CC BY-SA).\\n")
with zipfile.ZipFile(os.path.join(OUT, "reranker.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for name in sorted(os.listdir(save)):
        if name not in ("model.safetensors", "model.onnx" if use_small else "model.int8.onnx"):
            z.write(os.path.join(save, name), name)
print("Done. Download reranker.zip from the Output panel.", "Clearly better:", better)
''')
nb.cells=C
nb.metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"},"kaggle":{"accelerator":"nvidiaTeslaT4","isGpuEnabled":True,"isInternetEnabled":True,"language":"python","sourceType":"notebook"}}
nbf.validate(nb); nbf.write(nb,'/mnt/user-data/outputs/gramlab-article-picker.ipynb'); print('cells',len(C))
