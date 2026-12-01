"""Pull the trained models, the retrieval index and WordNet into ~/gramlab-data (or $GRAMLAB_DATA).

Prerequisite: the Kaggle CLI with YOUR token — `pip install kaggle`, then put kaggle.json (from kaggle.com → Settings →
API → Create New Token) in ~/.kaggle/ (Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json). The token stays on your machine.

    python scripts/download_models.py                 # models (from the repo) + WordNet (~100 MB), no Kaggle needed
    python scripts/download_models.py --index         # + BM25 over full Wikipedia (~4 GB)
    python scripts/download_models.py --shards        # + corpus shards (PubMed/WikiBio/arXiv, ~1.5 GB)
"""
import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

USER = "tarasfur"
D = Path(os.environ.get("GRAMLAB_DATA", Path.home() / "gramlab-data"))


def kaggle_output(kernel, dest):
    dest.mkdir(parents=True, exist_ok=True)
    print(f"→ kaggle kernels output {USER}/{kernel} -p {dest}")
    r = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "output", f"{USER}/{kernel}", "-p", str(dest)])
    if r.returncode:
        sys.exit(f"kaggle CLI failed for {kernel}; is ~/.kaggle/kaggle.json in place?")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--index", action="store_true"); ap.add_argument("--shards", action="store_true")
    ap.add_argument("--dense", action="store_true", help="also fetch the MiniLM dense index (gramlab-dense-index output, ~2 GB)")
    ap.add_argument("--refresh", action="store_true", help="re-download the index even if present (after a rebuild)")
    ap.add_argument("--medical", action="store_true", help="also fetch the full-text medical shard (gramlab-medwiki output) -> bm25_med/")
    a = ap.parse_args()
    D.mkdir(parents=True, exist_ok=True)
    # 1) models: shipped in the repo (models/*.pkl, 75 MB); the gramlab-corpus output has a newer about.pkl if reachable
    repo_models = Path(__file__).resolve().parent.parent / "models"
    m = D / "models"; m.mkdir(exist_ok=True)
    for f in ("frontend.pkl", "linker.pkl", "typer.pkl", "about.pkl", "summarizer.pkl"):
        if (repo_models / f).exists():
            shutil.copy(repo_models / f, m / f); print("  ", f, "(repo)")
    if not (m / "summarizer.pkl").exists():
        # the trained sentence scorer, when the gramlab-summarizer run has finished (a few KB); silent if not yet
        tmp0 = D / "_summ"
        try:
            r = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "output", f"{USER}/gramlab-summarizer", "-p", str(tmp0)], capture_output=True)
            src = next(tmp0.rglob("summarizer.pkl"), None)
            if src: shutil.copy(src, m / "summarizer.pkl"); print("   summarizer.pkl (gramlab-summarizer)")
        except Exception:
            pass
        shutil.rmtree(tmp0, ignore_errors=True)
    if a.shards:
        tmp2 = D / "_corpus"; kaggle_output("gramlab-corpus", tmp2)
        src = next(tmp2.rglob("about.pkl"), None)
        if src: shutil.copy(src, m / "about.pkl"); print("   about.pkl (gramlab-corpus)")
        (D / "shards").mkdir(exist_ok=True)
        for p in tmp2.rglob("*.jsonl"): shutil.copy(p, D / "shards" / p.name); print("  ", p.name)
        shutil.rmtree(tmp2, ignore_errors=True)
    # 2) WordNet 3.0 (nltk_data mirror)
    if not (D / "wordnet" / "index.noun").exists():
        z = D / "wordnet.zip"
        print("→ WordNet"); urllib.request.urlretrieve("https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip", z)
        zipfile.ZipFile(z).extractall(D); z.unlink()
    # 3) BM25 index
    if a.index and (a.refresh or not (D / "bm25" / "weights.npz").exists()):
        tmp3 = D / "_wiki"; kaggle_output("gramlab-fullwiki", tmp3)
        src = next((p.parent for p in tmp3.rglob("weights.npz")), None)
        if src is None: sys.exit("no weights.npz in gramlab-fullwiki output")
        if (D / "bm25").exists(): shutil.rmtree(D / "bm25")
        shutil.move(str(src), str(D / "bm25")); shutil.rmtree(tmp3, ignore_errors=True)
    if a.medical and (a.refresh or not (D / "bm25_med" / "weights.npz").exists()):
        tmp5 = D / "_med"; shutil.rmtree(tmp5, ignore_errors=True)
        try:
            kaggle_output("gramlab-medwiki", tmp5)
            src = next((p.parent for p in tmp5.rglob("weights.npz")), None)
            if src is None: print("note: no weights.npz in gramlab-medwiki output yet (notebook not finished?)")
            else:
                if (D / "bm25_med").exists(): shutil.rmtree(D / "bm25_med")
                shutil.move(str(src), str(D / "bm25_med"))
        except SystemExit:
            print("note: gramlab-medwiki output not available yet; skipping the medical shard")
        shutil.rmtree(tmp5, ignore_errors=True)
    if a.medical and (a.refresh or not (D / "bm25_it" / "weights.npz").exists()):
        tmp6 = D / "_dom"; shutil.rmtree(tmp6, ignore_errors=True)
        try:
            kaggle_output("gramlab-domains", tmp6)
            for w in tmp6.rglob("weights.npz"):
                name = w.parent.name                          # bm25_chemfood / bm25_finance / bm25_it
                if (D / name).exists(): shutil.rmtree(D / name)
                shutil.move(str(w.parent), str(D / name)); print("  ", name)
        except SystemExit:
            print("note: gramlab-domains output not available yet; skipping the domain shards")
        shutil.rmtree(tmp6, ignore_errors=True)
    if a.dense and (a.refresh or not (D / "dense" / "q.npy").exists()):
        tmp4 = D / "_dense"; shutil.rmtree(tmp4, ignore_errors=True); kaggle_output("gramlab-dense-index", tmp4)
        src = next((p.parent for p in tmp4.rglob("q.npy")), None)
        if src is None: sys.exit("no q.npy in gramlab-dense-index output")
        if (D / "dense").exists(): shutil.rmtree(D / "dense")
        shutil.move(str(src), str(D / "dense")); shutil.rmtree(tmp4, ignore_errors=True)
    print(f"\ndone → {D}\n  python -m gramlab.system.local status\n  python -m gramlab.system.local ask \"what is gravity\"")


if __name__ == "__main__":
    main()
