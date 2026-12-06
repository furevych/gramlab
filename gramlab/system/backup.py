"""Backups of the data the system produces itself — collected pages, project state, what it learned from chat,
small models — so that a run of the collector can always be undone.

A snapshot is one zip in <data>/backups/ holding: modules/ (collected and uploaded records), projects/ (collector
state, frontier, visited, demoted), user/ (facts taught in chat, library documents, feedback, query memory),
modules.json (the registry), models/summarizer*.pkl. The big downloaded shards (bm25*, dense, wordnet) are not
included: they come from Kaggle again. Restore unpacks a snapshot over those folders (the current state is snapshotted
first, so a restore can itself be undone) and the module shards are rebuilt from the restored records.
"""
from __future__ import annotations

import json
import os
import shutil
import time
import zipfile
from pathlib import Path

PARTS = ["modules", "projects", "user"]
FILES = ["modules.json"]
KEEP = 12


def _dest(d: Path) -> Path:
    b = d / "backups"
    b.mkdir(parents=True, exist_ok=True)
    return b


def create(d: Path, label: str = "", keep: int = KEEP) -> dict:
    """Write <data>/backups/gramlab-data-YYYYmmdd-HHMM[-label].zip; prune to the newest `keep`."""
    d = Path(d)
    stamp = time.strftime("%Y%m%d-%H%M")
    name = f"gramlab-data-{stamp}" + (f"-{label}" if label else "") + ".zip"
    path = _dest(d) / name
    n, size = 0, 0
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for part in PARTS:
            root = d / part
            if not root.exists():
                continue
            for f in root.rglob("*"):
                if f.is_file() and not f.name.endswith((".tmp", ".lock")):
                    z.write(f, f.relative_to(d).as_posix()); n += 1; size += f.stat().st_size
        for fn in FILES:
            if (d / fn).exists():
                z.write(d / fn, fn); n += 1; size += (d / fn).stat().st_size
        for f in (d / "models").glob("summarizer*.pkl"):
            z.write(f, f.relative_to(d).as_posix()); n += 1; size += f.stat().st_size
        manifest = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "files": n, "bytes": size, "label": label,
                    "projects": _project_summary(d)}
        z.writestr("MANIFEST.json", json.dumps(manifest, indent=1))
    prune(d, keep)
    return {"name": name, "path": str(path), "files": n, "bytes": size, "zipped": path.stat().st_size, "when": manifest["when"]}


def _project_summary(d: Path) -> dict:
    out = {}
    for pj in (d / "projects").glob("*/project.json") if (d / "projects").exists() else []:
        try:
            st = json.load(open(pj, encoding="utf-8"))
            out[st.get("name", pj.parent.name)] = {"accepted": st.get("accepted", 0), "fetched": st.get("fetched", 0)}
        except Exception:
            continue
    return out


def listing(d: Path) -> list:
    out = []
    for p in sorted(_dest(Path(d)).glob("gramlab-data-*.zip"), reverse=True):
        item = {"name": p.name, "zipped": p.stat().st_size, "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))}
        try:
            with zipfile.ZipFile(p) as z:
                item.update({k: v for k, v in json.loads(z.read("MANIFEST.json")).items() if k in ("files", "bytes", "label", "projects", "when")})
        except Exception:
            pass
        out.append(item)
    return out


def prune(d: Path, keep: int = KEEP):
    files = sorted(_dest(Path(d)).glob("gramlab-data-*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in files[keep:]:
        if "-keep" in p.name:          # a snapshot labelled 'keep' is never pruned
            continue
        try:
            p.unlink()
        except Exception:
            pass


def restore(d: Path, name: str) -> dict:
    """Replace modules/, projects/, user/, modules.json (and the summarizer weights) with the snapshot's content.
    The current state is snapshotted first as '-before-restore'."""
    d = Path(d)
    src = _dest(d) / name
    if not src.exists() or not src.name.startswith("gramlab-data-"):
        raise FileNotFoundError(name)
    before = create(d, label="before-restore")
    with zipfile.ZipFile(src) as z:
        names = z.namelist()
        for part in PARTS:
            if any(n.startswith(part + "/") for n in names) and (d / part).exists():
                shutil.rmtree(d / part)
        for n in names:
            if n == "MANIFEST.json" or n.endswith("/"):
                continue
            target = d / n
            if not str(target.resolve()).startswith(str(d.resolve())):
                continue                                   # zip-slip guard
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(n) as fi, open(target, "wb") as fo:
                shutil.copyfileobj(fi, fo)
    # module shards are derived from records: drop them so they are rebuilt from the restored records
    for sh in d.glob("bm25_mod_*"):
        shutil.rmtree(sh, ignore_errors=True)
    return {"restored": name, "before": before["name"]}


def copy_latest(d: Path, dest_dir: str) -> dict:
    """Copy the newest snapshot to another folder (a removable drive)."""
    files = sorted(_dest(Path(d)).glob("gramlab-data-*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise FileNotFoundError("no snapshot yet")
    dst = Path(dest_dir)
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(files[0], dst / files[0].name)
    return {"copied": files[0].name, "to": str(dst / files[0].name)}
