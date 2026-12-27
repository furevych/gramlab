"""Data modules: external collections (a folder on a flash drive, a share, a project directory) that the app scans,
indexes into their own shard, switches on and off, and reads with the options you set — domain, credibility tier,
retrieval weight, chunk size. No retraining: a module is text to index; facts and records are read at question time.

Layout of a module folder
    my-module/
      module.json            manifest (optional — generated with defaults if absent)
      *.txt, *.md            one document per file; title = first '# heading' or the file name
      *.jsonl                one document per line: {"title": ..., "text": ..., "source": ..., "date": ...}
      *.csv                  columns title,text[,source,date]
      *.html                 tags stripped; <title> or <h1> as title
      subfolders             walked (depth ≤ 4); a subfolder with its own module.json is a separate module

module.json
    {"name": "cardiology-notes", "domain": "medical", "tier": 1, "weight": 1.3, "language": "en",
     "chunk_words": 100, "date": "2026-11", "notes": "internal guidelines, reviewed", "enabled": true}
    tier: 1 filings/regulators/papers/your own reviewed material · 2 encyclopaedia · 3 news/unreviewed
    weight: multiplier on retrieval scores (1.0 neutral); domain: medical | chemfood | finance | it | general

Registry: <data>/modules.json — every known module, its source path, options, build time and counts.
Shards:   <data>/bm25_mod_<name>/ — the module's index; the source may be unplugged afterwards.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import time
from pathlib import Path

DEFAULTS = {"domain": "general", "tier": 2, "weight": 1.2, "language": "en", "chunk_words": 100, "date": "", "notes": "", "enabled": True}
TEXT_EXT = {".txt", ".md", ".markdown", ".jsonl", ".csv", ".html", ".htm"}


def registry_path(d):
    return Path(d) / "modules.json"


def load_registry(d):
    p = registry_path(d)
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        reg = json.load(f)
    for rec in reg.values():                                   # a portable copy stores paths relative to its data folder
        q = str(rec.get("path") or "")
        if q and re.match(r"(?:modules|incoming)/", q):
            rec["path"] = str(Path(d) / q)
    return reg


def save_registry(d, reg):
    """Paths inside the data folder are stored relative to it, so the folder can move (USB drive letters change)."""
    out = {}
    for name, rec in reg.items():
        try:
            rec = {**rec, "path": Path(rec["path"]).relative_to(Path(d)).as_posix()} if rec.get("path") else rec
        except ValueError:
            pass
        out[name] = rec
    p = registry_path(d); tmp = p.with_name(p.name + ".tmp"); tmp.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8"); os.replace(tmp, p)


def _slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "module"


def _title_of(path: Path, text: str):
    m = re.search(r"^#\s+(.+)$", text, re.M)
    if m:
        return m.group(1).strip()
    m = re.search(r"<title>(.*?)</title>|<h1[^>]*>(.*?)</h1>", text, re.I | re.S)
    if m:
        return re.sub(r"<[^>]+>", "", m.group(1) or m.group(2)).strip()
    return path.stem.replace("_", " ").replace("-", " ").strip()


def _strip_html(t):
    t = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", t, flags=re.S | re.I)
    t = re.sub(r"<br\s*/?>|</p>|</div>|</h\d>|</li>", "\n", t, flags=re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"[ \t]+", " ", t)


def read_documents(folder: Path, max_depth=4):
    """Yield {"title","text","source","date"} for every document in the module folder."""
    folder = Path(folder)
    for root, dirs, files in os.walk(folder):
        depth = len(Path(root).relative_to(folder).parts)
        if depth > max_depth:
            dirs[:] = []; continue
        if Path(root) != folder and (Path(root) / "module.json").exists():
            dirs[:] = []; continue                              # a nested module is its own module
        has_records = any(f.lower().endswith((".jsonl", ".csv")) for f in files)
        for fn in sorted(files):
            p = Path(root) / fn
            ext = p.suffix.lower()
            if ext not in TEXT_EXT or fn.startswith("."):
                continue
            if has_records and ext in (".md", ".txt", ".markdown", ".html", ".htm"):
                continue                                        # README / coverage notes beside record files are not data
            try:
                raw = p.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            rel = str(p.relative_to(folder))
            if ext == ".jsonl":
                for line in raw.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    if r.get("title") and r.get("text"):
                        yield {"title": str(r["title"]), "text": str(r["text"]), "source": r.get("source") or rel, "date": r.get("date", "")}
            elif ext == ".csv":
                for r in csv.DictReader(io.StringIO(raw)):
                    if r.get("title") and r.get("text"):
                        yield {"title": r["title"], "text": r["text"], "source": r.get("source") or rel, "date": r.get("date", "")}
            else:
                text = _strip_html(raw) if ext in (".html", ".htm") else raw
                text = re.sub(r"^#\s+.+\n", "", text, count=1)
                if len(text.split()) >= 5:
                    yield {"title": _title_of(p, raw), "text": text.strip(), "source": rel, "date": ""}


def scan(d, path) -> list:
    """Find modules under `path` (a folder with module.json, or any folder with documents) and register them.
    Returns the registered module records (not yet built)."""
    base = Path(path).expanduser()
    if not str(path).strip() or str(path).strip() in (".", "./", ".\\"):
        raise ValueError("give the full path of the data folder (e.g. E:\\research\\drug-monographs), not '.'")
    if not base.exists():
        raise FileNotFoundError(f"{base} does not exist (drive unplugged?)")
    base = base.resolve()
    if (base / ".git").exists() or (base / "gramlab" / "__init__.py").exists() or base == Path.home():
        raise ValueError(f"{base} looks like a code repository or the home folder, not a data module")
    found = []
    manifests = sorted(base.rglob("module.json")) if base.is_dir() else []
    if not manifests and base.is_dir():
        manifests = [base / "module.json"]                     # a bare folder of documents is one module
    reg = load_registry(d)
    for mf in manifests:
        folder = mf.parent
        try:
            man = json.load(open(mf, encoding="utf-8")) if mf.exists() else {}
        except Exception:
            man = {}
        name = _slug(man.get("name") or folder.name)
        rec = dict(DEFAULTS); rec.update({k: v for k, v in man.items() if k in DEFAULTS or k == "name"})
        rec["name"] = name; rec["path"] = str(folder); rec["manifest"] = mf.exists()
        n_docs = sum(1 for _ in read_documents(folder))
        rec["documents"] = n_docs
        if not mf.exists() and n_docs:
            try:
                json.dump({"name": name, **{k: rec[k] for k in DEFAULTS}}, open(mf, "w", encoding="utf-8"), indent=1)
                rec["manifest"] = True
            except Exception:
                pass
        if n_docs:
            old = reg.get(name, {})
            rec["built"] = old.get("built", ""); rec["passages"] = old.get("passages", 0)
            reg[name] = rec; found.append(rec)
    save_registry(d, reg)
    return found


def set_options(d, name, **opts):
    reg = load_registry(d)
    if name not in reg:
        raise KeyError(f"no module named {name}; scan its folder first")
    for k, v in opts.items():
        if k in DEFAULTS and v is not None:
            if k in ("tier", "chunk_words"):
                v = int(v)
            elif k == "weight":
                v = float(v)
            elif k == "enabled":
                v = bool(v) if not isinstance(v, str) else v.lower() in ("1", "true", "yes", "on")
            reg[name][k] = v
    save_registry(d, reg)
    return reg[name]


def build(d, name, log=None):
    """Index the module into <data>/bm25_mod_<name>/ (full text, sentence-aligned windows of chunk_words)."""
    from ..retrieval import BM25Index, split_passages
    reg = load_registry(d)
    rec = reg[name]
    folder = Path(rec["path"])
    if not folder.exists():
        raise FileNotFoundError(f"{folder} not reachable (drive unplugged?) — the existing shard, if any, stays")
    pairs, n = [], 0
    for doc in read_documents(folder):
        n += 1
        for p in split_passages(doc["text"], max_words=int(rec.get("chunk_words", 100)), min_words=10):
            if len(p.split()) >= 5:
                pairs.append((doc["title"], p))
    out = Path(d) / f"bm25_mod_{name}"
    if not pairs:
        return {"documents": 0, "passages": 0}
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        BM25Index.build(pairs, str(out), log_every=10 ** 9)
    json.dump({"name": name, "domain": rec.get("domain"), "tier": rec.get("tier"), "weight": rec.get("weight"), "date": rec.get("date"),
               "built": time.strftime("%Y-%m-%d %H:%M"), "documents": n, "passages": len(pairs), "path": str(folder)},
              open(out / "module.json", "w", encoding="utf-8"), indent=1)
    rec["built"] = time.strftime("%Y-%m-%d %H:%M"); rec["documents"] = n; rec["passages"] = len(pairs)
    save_registry(d, reg)
    return {"documents": n, "passages": len(pairs), "shard": str(out)}


def remove(d, name):
    import shutil
    reg = load_registry(d)
    reg.pop(name, None); save_registry(d, reg)
    shutil.rmtree(Path(d) / f"bm25_mod_{name}", ignore_errors=True)
    return {"removed": name}


def enabled_shards(d):
    """(name, path, weight, tier, domain) for every enabled, built module — what the loader mounts."""
    out = []
    for name, rec in load_registry(d).items():
        shard = Path(d) / f"bm25_mod_{name}"
        if rec.get("enabled", True) and (shard / "weights.npz").exists():
            out.append((name, str(shard), float(rec.get("weight", 1.2)), int(rec.get("tier", 2)), rec.get("domain", "general")))
    return out


def upload(d: Path, filename: str, data_b64: str, name: str = ""):
    """Store an uploaded zip (one or many module folders) or a single .jsonl under <data>/modules/ and scan it.
    Zip entries are confined to the target folder (no absolute paths or '..'). Returns the scan result."""
    import base64, io, zipfile
    raw = base64.b64decode(data_b64 or "")
    if not raw:
        raise ValueError("empty upload")
    root = d / "modules"; root.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", (name or Path(filename).stem)).strip("-") or "upload"
    if filename.lower().endswith(".jsonl"):
        folder = root / stem; folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{stem}.jsonl").write_bytes(raw)
        if not (folder / "module.json").exists():
            json.dump({**DEFAULTS, "name": stem}, open(folder / "module.json", "w", encoding="utf-8"), indent=1)
        return scan(d, str(folder))
    if not zipfile.is_zipfile(io.BytesIO(raw)):
        raise ValueError("upload a .zip or a .jsonl")
    z = zipfile.ZipFile(io.BytesIO(raw))
    names = [n for n in z.namelist() if not n.endswith("/")]
    # unpack into <modules>/<stem>/ unless the zip already holds top-level module folders with module.json
    tops = {n.split("/")[0] for n in names if "/" in n}
    has_manifests = any(n.endswith("module.json") and n.count("/") == 1 for n in names)
    target = root if (has_manifests and tops) else root / stem
    target.mkdir(parents=True, exist_ok=True)
    for n in names:
        p = (target / n).resolve()
        if not str(p).startswith(str(target.resolve())):
            continue                                           # zip-slip
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(z.read(n))
    scanned = []
    if target == root:
        for t in sorted(tops):
            if (root / t / "module.json").exists() or any((root / t).glob("*.jsonl")):
                scanned += scan(d, str(root / t))
    else:
        if not (target / "module.json").exists() and not any(target.rglob("module.json")):
            json.dump({**DEFAULTS, "name": stem}, open(target / "module.json", "w", encoding="utf-8"), indent=1)
        scanned = scan(d, str(target))
    return scanned
