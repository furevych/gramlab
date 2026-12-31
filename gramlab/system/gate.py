"""The gatekeeper: brings a new library from Kaggle, puts it to the exam, and keeps it only if it helps (docs/TOOLS.md).

  look      is there a finished run of the notebook that is not here yet?  (the Kaggle program of this computer, with its own sign-in)
  bring     download, check, put beside the others as <data>/bm25_deep-<date>
  exam      the examiner measures the 400 exam questions with it, offline and online
  decide    kept when at least 4 more of the 400 are right and sure mistakes do not grow by more than 3 points; otherwise switched off (a file OFF), nothing is lost
"""
import json, re, shutil, subprocess, sys, threading, time
from pathlib import Path

KERNEL = "tarasfur/gramlab-deep"
NEED, SURE = 4, .03


def active(d):
    """the deep library in use: the newest folder that is not switched off"""
    F = [p for p in sorted(Path(d).glob("bm25_deep-*")) if (p / "weights.npz").exists() and not (p / "OFF").exists()]
    return F[-1] if F else None


def titles(d, _kept={}):
    p = active(d)
    if p is None or not (p / "articles.txt").exists(): return set(), 0
    if _kept.get("p") != p: _kept.update(p=p, t={x.lower() for x in (p / "articles.txt").read_text(encoding="utf-8").split("\n") if x})
    return _kept["t"], (p / "meta.json").stat().st_mtime


def compare(old, new):
    """(keep?, words). old, new: exam rows; the marks say question by question what changed"""
    n = new["n"]; net = round((new["right"] - old["right"]) * n); w = f"{round(old['right'] * n)} -> {round(new['right'] * n)} of {n} right"
    a, b = old.get("marks"), new.get("marks")
    if a and b and len(a) == len(b): w += f" ({sum(x < y for x, y in zip(a, b))} won, {sum(x > y for x, y in zip(a, b))} lost)"
    sure = new["confidently_wrong"] - old["confidently_wrong"]; return net >= NEED and sure <= SURE, w + f"; wrong but sure {old['confidently_wrong']:.1%} -> {new['confidently_wrong']:.1%}"


class Gate(threading.Thread):
    def __init__(self, d, board, gym, reload, run=None, every=6 * 3600):
        super().__init__(daemon=True, name="gate"); self.d, self.board, self.gym, self.reload, self.every = Path(d), board, gym, reload, every; self.run_cli = run or self._cli; self.path = self.d / "board" / "gate.json"; self.state = {"state": "nothing yet"}
        try: self.state.update(json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, ValueError): pass
        gym.library = active(d).name if active(d) else ""

    def save(self, **k): self.state.update(k); self.path.write_text(json.dumps(self.state, ensure_ascii=False, indent=1), encoding="utf-8")

    @staticmethod
    def _cli(*a, timeout=4 * 3600):
        r = subprocess.run([sys.executable, "-m", "kaggle", *a], capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace"); return r.returncode, (r.stdout or "") + (r.stderr or "")

    def look(self):
        """a mark of the newest finished run, '' when there is none or it is the one we know"""
        code, out = self.run_cli("kernels", "status", KERNEL, timeout=120); self.save(looked=time.strftime("%Y-%m-%d %H:%M"), said=out.strip()[-200:])
        if code or not re.search(r"complete", out, re.I): return ""
        code, out = self.run_cli("kernels", "files", KERNEL, timeout=120)
        mark = "|".join(sorted(re.findall(r"\S*(?:info\.json|weights\.npz).*", out)))[:400] if not code else ""
        mark = mark or "first"; return "" if mark == self.state.get("mark") else mark

    def bring(self, mark):
        tmp = self.d / "incoming" / "deep"; shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True); self.save(state="downloading"); code, out = self.run_cli("kernels", "output", KERNEL, "-p", str(tmp))
        src = next((p.parent for p in tmp.rglob("weights.npz")), None)
        if code or src is None: self.save(state="download failed", said=out.strip()[-200:]); return False
        try:
            info = json.loads((src / "info.json").read_text(encoding="utf-8")); from ..retrieval import BM25Index
            ix = BM25Index.load(str(src)); assert len(ix) == info["passages"] > 0 and ix.passage(len(ix) - 1)["text"] and ix.search("water", k=1) is not None, "the library is damaged"
            if getattr(ix, "_fh", None): ix._fh.close()
            del ix
        except Exception as e:
            self.save(state="refused", why=f"{type(e).__name__}: {e}"[:200], mark=mark); return False
        import gc
        gc.collect(); new = self.d / ("bm25_deep-" + time.strftime("%Y%m%d%H%M")); shutil.move(str(src), str(new)); shutil.rmtree(tmp, ignore_errors=True)
        before = {m: self.last(m) for m in ("offline", "online")}; old = [p.name for p in self.d.glob("bm25_deep-*") if p != new and not (p / "OFF").exists()]
        for n in old: (self.d / n / "OFF").write_text("while a newer one is tested")
        self.save(state="exam", mark=mark, folder=new.name, before=before, old=old, info={k: info.get(k) for k in ("articles", "passages", "built", "source")}); self.board.log("gatekeeper", f"new library: {info['articles']:,} articles, {info['passages']:,} passages; the exam decides")
        self.gym.library = new.name; self.reload(); return True

    def last(self, mode, library=None):
        from .gym import read
        R = [r for r in read(self.gym.dir / "scores.jsonl") if r.get("mode") == mode and (library is None or r.get("library", "") == library)]; return R[-1] if R else None

    def decide(self):
        if self.state.get("state") != "exam": return None
        A = {m: self.last(m, self.state["folder"]) for m in ("offline", "online")}
        if not all(A.values()): return None
        B = self.state["before"]; R = {m: compare(B[m], A[m]) if B.get(m) else (True, "no exam before") for m in A}; keep = R["offline"][0]; words = f"offline {R['offline'][1]}; online {R['online'][1]}"; f = self.d / self.state["folder"]
        if keep: self.save(state="kept", result=words); [shutil.rmtree(self.d / n, ignore_errors=True) for n in self.state.get("old", [])]
        else:
            (f / "OFF").write_text(words, encoding="utf-8"); [(self.d / n / "OFF").unlink(missing_ok=True) for n in self.state.get("old", [])]; self.save(state="switched off", result=words); self.gym.library = active(self.d).name if active(self.d) else ""; self.reload()
        if keep:
            from .workboard import ask_about
            self.gym.ready = time.time() + 5; self.board.log("gatekeeper", f"{ask_about(self.board, titles(self.d)[0])} questions go back to the examiner")
        self.board.log("gatekeeper", ("kept: " if keep else "switched off: ") + words); return keep

    def run(self):
        time.sleep(60); nxt = 0
        while True:
            try:
                self.decide()
                if time.time() > nxt and self.state.get("state") not in ("exam", "downloading") or self.state.pop("now", None):
                    nxt = time.time() + self.every; mark = self.look()
                    if mark: self.bring(mark)
            except Exception as e: self.save(error=f"{time.strftime('%m-%d %H:%M')} {type(e).__name__}: {e}"[:200])
            for _ in range(60):
                if self.state.get("now"): break
                time.sleep(5)
