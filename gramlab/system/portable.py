"""A complete copy of gramlab on a USB drive (or any folder) that runs on another Windows computer with nothing installed.

    <target>\\
      gramlab.exe          double-click: starts the app from this folder
      start gramlab.bat    the same, if the exe is blocked
      READ ME FIRST.txt
      python\\              this computer's Python with only the libraries gramlab needs
      app\\gramlab\\         the program
      data\\                the index, collected articles, tables, picker, what it learned

Running it again refreshes the copy: unchanged files are skipped. Every copied file is compared
with its original, and the finished copy is started once with an empty environment and asked three questions. Collectors and training are switched off in the copy, so two computers do not collect the same articles.
Never copied: the Kaggle token, passwords, backups, logs, unfinished downloads.
"""
import json, os, re, shutil, subprocess, sys, threading, time, zlib
from pathlib import Path

NAME = "gramlab-portable"
SKIP_DATA = {"_dom", "_dense", "_core", "_wiki", "backups"}
ROOTS = ("numpy", "scipy", "scikit-learn", "joblib", "onnxruntime", "tokenizers")      # what gramlab imports; their own needs are looked up
NOT_NEEDED = {"huggingface-hub"}                                                   # tokenizers: only for downloading models
SKIP_PY = {"__pycache__", "test", "tests", "idlelib", "turtledemo", "tkinter", "ensurepip", "site-packages", "lib2to3", "Doc", "Tools", "include", "libs", "tcl", "Scripts", "share", "etc"}
EXE = Path(__file__).parent / "data" / "gramlab.exe"                            # built from scripts/launcher.c
JOB = {"state": "idle", "message": "", "done": 0, "total": 0, "copied": 0, "files": 0, "target": ""}


class Stop(Exception):
    pass


def _crc(f):
    c = 0
    with open(f, "rb") as h:
        while b := h.read(8 << 20):
            c = zlib.crc32(b, c)
    return c


def put(src, dst, check=True):
    """Copy one file unless the same one is already there; read it back and compare. Returns bytes written."""
    s = src.stat()
    if dst.exists():
        d = dst.stat()
        if d.st_size == s.st_size and abs(d.st_mtime - s.st_mtime) < 3:            # FAT keeps times in steps of 2 s
            if not JOB.get("verify"):
                return 0
            JOB["checked"] = JOB.get("checked", 0) + 1; JOB["checked_bytes"] = JOB.get("checked_bytes", 0) + s.st_size
            if _crc(src) == _crc(dst):
                return 0
            JOB["damaged"] = JOB.get("damaged", 0) + 1
    dst.parent.mkdir(parents=True, exist_ok=True); tmp = dst.with_name(dst.name + ".part"); c = 0; n = 0
    with open(src, "rb") as a, open(tmp, "wb") as b:
        while x := a.read(8 << 20):
            b.write(x); c = zlib.crc32(x, c); n += len(x); JOB["done"] += len(x)
        b.flush()
        if n > 4 << 20:                                                       # thousands of small files would crawl otherwise
            os.fsync(b.fileno())
    if check and _crc(tmp) != c:
        tmp.unlink(missing_ok=True); raise Stop(f"{dst.name} did not read back correctly: the drive may be faulty")
    os.replace(tmp, dst); os.utime(dst, (s.st_atime, s.st_mtime)); JOB["copied"] += 1
    return n


def walk(root, skip=()):
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in skip and d != "__pycache__"]
        for f in files:
            if not f.endswith((".pyc", ".tmp", ".lock", ".part")):
                yield Path(base) / f


def mirror(pairs, keep_root=None):
    for a, b in pairs:
        put(a, b); JOB["files"] += 1


def libraries(site):
    """Every file of the needed libraries, their own requirements and licences included."""
    from importlib import metadata as md
    key = lambda n: re.sub(r"[-_.]+", "-", n).lower()
    dists = {key(x.metadata["Name"]): x for x in md.distributions(path=[str(site)]) if x.metadata["Name"]}; todo, seen, out = [key(r) for r in ROOTS], set(), set()
    while todo:
        n = todo.pop()
        if n in seen or n in NOT_NEEDED or n not in dists:
            continue
        seen.add(n)
        for r in dists[n].requires or []:
            if "extra ==" not in r.replace("extra==", "extra =="):
                todo.append(key(re.match(r"[A-Za-z0-9._-]+", r).group(0)))
        for f in dists[n].files or []:
            q = Path(os.path.normpath(site / f)); parts = Path(f).parts
            if ".." not in parts and "__pycache__" not in parts and not ({"tests", "test"} & set(parts)) and q.is_file():
                out.add(q)
    return sorted(out)


def plan(d, target):
    """What goes where. `live` files change while the app runs and are copied with the collectors paused."""
    d, t = Path(d), Path(target); repo = Path(__file__).resolve().parents[2]; base = Path(sys.base_prefix); site = next((Path(p) for p in sys.path if p.endswith("site-packages") and Path(p).is_dir()), None)
    py = [(f, t / "python" / f.relative_to(base)) for f in walk(base, SKIP_PY) if f.parent == base and f.suffix.lower() in (".exe", ".dll", ".txt") or base / "Lib" in f.parents or base / "DLLs" in f.parents]
    if site:
        py += [(f, t / "python" / "Lib" / "site-packages" / f.relative_to(site)) for f in libraries(site)]
    sysdir = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"      # runtime DLLs a fresh Windows may lack (allowed next to the program)
    for n in ("msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "vcruntime140.dll", "vcruntime140_1.dll", "concrt140.dll", "vcomp140.dll"):
        if (sysdir / n).exists():
            py = [x for x in py if x[1] != t / "python" / n] + [(sysdir / n, t / "python" / n)]
    app = [(f, t / "app" / f.relative_to(repo)) for part in ("gramlab", "docs", "models") for f in walk(repo / part)] + [(f, t / "app" / f.name) for f in (repo / "README.md", repo / "RESULTS.md") if f.exists()]
    still, live = [], []
    for f in walk(d, SKIP_DATA):
        r = f.relative_to(d); top = r.parts[0]
        if len(r.parts) == 1 and (f.suffix in (".log", ".id") or f.name.startswith("gramlab-")) or f.name == "kaggle.json":
            continue
        (live if top in ("projects", "modules", "user", "incoming", "datasets") or top.startswith(("bm25_mod_", "bm25_user", "bm25_chat")) or len(r.parts) == 1 else still).append((f, t / "data" / r))
    return py, app, still, live


README = """gramlab - portable copy
=======================

HOW TO START
1. Double-click  gramlab.exe
   If Windows says "Windows protected your PC": click "More info", then "Run anyway".
   (It says so because the file has no paid signature.) If the exe is blocked, use  start gramlab.bat
2. A black window opens. Loading takes several minutes, longer from a slow USB drive.
3. Your browser opens gramlab by itself. Close the black window to stop it.

FASTER: copy this whole folder to the other computer's disk and start it there.

NEEDS: Windows 10 or 11, 64-bit, {ram}. No installation, no internet.

GOOD TO KNOW
- Collectors and training are switched OFF in this copy. Switch them on in the Collect and Training tabs if you want.
- What you change here stays here. It is not sent back to the first computer.
- The copy holds your notes, taught facts and chat feedback, and the drive is not encrypted. Keep it safe.
- Refreshing replaces the data in this copy, including anything you added here.
- To refresh this copy: on the first computer open gramlab, Collect tab, "Copy to USB".

Copy made: {when}   Version: {rev}
"""

BAT = '@echo off\r\ncd /d "%~dp0"\r\nset "GRAMLAB_DATA=%~dp0data"\r\nset "PYTHONPATH=%~dp0app"\r\nset PYTHONHOME=\r\nset PYTHONNOUSERSITE=1\r\nset PYTHONDONTWRITEBYTECODE=1\r\ntitle gramlab\r\necho gramlab is loading. This takes several minutes. Your browser will open by itself.\r\n"%~dp0python\\python.exe" -B -m gramlab.system.app --free-port\r\necho.\r\necho gramlab has stopped.\r\npause\r\n'


def isolate(t):
    """python311._pth: the copy uses only its own folders, whatever Python the other computer has installed."""
    v = f"{sys.version_info.major}{sys.version_info.minor}"
    (Path(t) / "python" / f"python{v}._pth").write_text("Lib\nDLLs\nLib\\site-packages\n..\\app\n", encoding="ascii")


def tidy(t):
    """In the copy only: relative module paths, collectors and training off, no half-written last lines."""
    data = Path(t) / "data"; reg = data / "modules.json"
    if reg.exists():
        r = json.loads(reg.read_text(encoding="utf-8"))
        for name, rec in r.items():
            m = re.search(r"[\\/](modules|incoming)[\\/]([^\\/]+)[\\/]?$", str(rec.get("path", "")))
            if m:
                rec["path"] = f"{m.group(1)}/{m.group(2)}"
        reg.write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
    for f in list((data / "projects").glob("*/project.json*")) + [data / "user" / "gym" / "state.json"]:
        if f.exists():
            s = json.loads(f.read_text(encoding="utf-8"))
            for k in ("enabled", "on"):
                if k in s:
                    s[k] = False
            f.write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    bad = 0
    for top in ("projects", "user", "modules"):
        for f in (data / top).rglob("*.jsonl"):
            b = f.read_bytes()
            if b and not b.endswith(b"\n"):
                try:
                    json.loads(b.rsplit(b"\n", 1)[-1])
                except ValueError:
                    f.write_bytes(b.rsplit(b"\n", 1)[0] + b"\n" if b"\n" in b else b""); bad += 1
    return bad


def memory():
    """Memory this running app uses, in GB: what the other computer needs too."""
    try:
        import ctypes
        from ctypes import wintypes

        class C(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in ("peak", "now", "a", "b", "c", "d", "page", "peakpage")]
        c = C(); c.cb = ctypes.sizeof(c); k = ctypes.WinDLL("kernel32"); p = ctypes.WinDLL("psapi"); k.GetCurrentProcess.restype = wintypes.HANDLE
        p.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        return round(max(c.now, c.page) / 1e9, 1) if p.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb) else None
    except Exception:
        return None


def free_memory():
    """Free memory of this computer in GB, or None."""
    try:
        import ctypes

        class M(ctypes.Structure):
            _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(x, ctypes.c_ulonglong) for x in ("total", "avail", "tpage", "apage", "tvirt", "avirt", "ext")]
        m = M(); m.n = ctypes.sizeof(m); return round(m.avail / 1e9, 1) if ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(m)) else None
    except Exception:
        return None


def check(t, light=False):
    """Start the copy's own Python with an empty environment and let the copy answer three questions.
    light: this computer has no room for a second full index, so only the program, tables, picker and one shard are tried."""
    t = Path(t); root = os.environ.get("SystemRoot", r"C:\Windows")
    env = {"SystemRoot": root, "PATH": f"{root}\\System32", "TEMP": os.environ.get("TEMP", str(t)), "USERPROFILE": str(t / "data"), "GRAMLAB_DATA": str(t / "data"), "PYTHONPATH": str(t / "app"), "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    exe = t / "python" / ("python.exe" if os.name == "nt" else "bin/python3")
    r = subprocess.run([str(exe), "-B", "-m", "gramlab.system.portable", "light" if light else "selftest"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, cwd=str(t), timeout=3000)
    line = next((l for l in reversed(r.stdout.splitlines()) if l.startswith("{")), "")
    if r.returncode or not line:
        raise Stop("the copy did not start: " + (r.stderr or r.stdout)[-600:])
    return json.loads(line)


def light():
    t0 = time.time()
    from .local import data_dir
    from . import app, rerank  # noqa: F401  (every import of the real start)
    from .tables import Tables
    from ..retrieval import BM25Index
    d = Path(data_dir()); shard = min((f.parent for f in d.glob("bm25_mod_*/weights.npz")), key=lambda f: (f / "weights.npz").stat().st_size); ix = BM25Index.load(str(shard)); tb = Tables(d); pk = rerank.load(d)
    print(json.dumps({"light": True, "loaded_s": round(time.time() - t0), "python": sys.executable, "module": __file__, "data": str(d), "shard": shard.name, "passages": len(ix), "first": ix.passage(0)["title"], "tables": sum(tb.file(x.name) is not None for x in (d / "datasets").glob("*")), "picker": pk is not None}), flush=True)


def selftest():
    t0 = time.time()
    from .local import data_dir, load
    from . import rerank
    from .tables import Tables
    chat, _ = load(); chat.tables = Tables(data_dir()); chat.picker = rerank.load(data_dir()); chat.span_reader = __import__("gramlab.system.reader", fromlist=["load"]).load(data_dir()); out = {"loaded_s": round(time.time() - t0), "python": sys.executable, "module": __file__, "data": str(data_dir()), "passages": len(chat.index), "shards": len(chat.index.shards), "picker": chat.picker is not None, "answers": []}
    for q in ("who wrote the old man and the sea", "inflation in ukraine in 2022", "what is a bond in finance"):
        a = chat.ask(q); out["answers"].append([q, a.title, a.text[:120]])
    print(json.dumps(out), flush=True)


def run(d, target, pause, rev=""):
    t = Path(target); t.mkdir(parents=True, exist_ok=True); JOB.update(state="running", message="counting files", done=0, total=0, copied=0, files=0, target=str(t), check=None, error="")
    py, app, still, live = plan(d, t); allf = py + app + still + live; need = sum(a.stat().st_size for a, b in allf if a.exists() and not (b.exists() and b.stat().st_size == a.stat().st_size)); free = shutil.disk_usage(t).free
    JOB.update(total=need, files_total=len(allf))
    if need * 1.03 > free:
        raise Stop(f"not enough room: {need / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free")
    JOB["message"] = "copying the program"; mirror(py + app); (t / "app" / "VERSION").write_text(rev, encoding="utf-8")
    JOB["message"] = "copying the large index"; mirror(still)
    JOB["message"] = "copying your articles and progress (collectors wait)"
    with pause:
        live = plan(d, t)[3]; mirror([(a, b) for a, b in live if a.exists()]); JOB["repaired"] = tidy(t)
    want = {b for _, b in still} | {b for _, b in live}                            # files that left the original leave the copy too
    for f in walk(t / "data"):
        if f not in want and f.relative_to(t / "data").parts[0].startswith("bm25"):
            f.unlink()
    g = memory(); ram = f"{int(g) + 1} GB of free memory (a computer with 16 GB or more)" if g else "9 GB of free memory (a computer with 16 GB or more)"
    (t / "READ ME FIRST.txt").write_text(README.format(ram=ram, when=time.strftime("%Y-%m-%d %H:%M"), rev=rev), encoding="utf-8", newline="\r\n"); (t / "start gramlab.bat").write_text(BAT, encoding="ascii", newline=""); put(EXE, t / "gramlab.exe")
    if os.name == "nt":
        isolate(t)
    JOB["memory_gb"] = g; JOB["message"] = "testing the copy: starting it from the drive"; JOB["free_gb"] = fm = free_memory(); JOB["check"] = check(t, light=bool(g and fm and fm < g * 1.2))
    JOB.update(state="done", message="the copy starts and answers", when=time.strftime("%Y-%m-%d %H:%M"))


def start(d, target, pause, rev="", verify=False):
    """verify: also read every file already on the drive and copy damaged ones again (after a power cut)."""
    if JOB["state"] == "running":
        return JOB
    to = Path(str(target).strip().strip('"') or "."); to = to if to.name.lower() == NAME else to / NAME
    if not to.anchor or not Path(to.anchor).exists():
        raise ValueError(f"{to.anchor or target} is not there: is the drive plugged in?")
    if Path(d).resolve() in to.resolve().parents or to.resolve() in Path(d).resolve().parents:
        raise ValueError("choose a folder outside gramlab's own data")
    JOB.update(state="running", message="starting", target=str(to), verify=bool(verify), checked=0, checked_bytes=0, damaged=0)

    def work():
        try:
            run(d, to, pause, rev)
        except Exception as e:
            JOB.update(state="failed", message=str(e) if isinstance(e, Stop) else f"{type(e).__name__}: {e}")
    threading.Thread(target=work, daemon=True).start(); return JOB


if __name__ == "__main__" and sys.argv[1:] in (["selftest"], ["light"]):
    selftest() if sys.argv[1] == "selftest" else light()
