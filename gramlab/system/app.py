"""A small local web app over the system: chat, tuning, component selection, text analysis.

    python -m gramlab.system.app            # http://127.0.0.1:8765
    python -m gramlab.system.app --port 9000 --writer Qwen/Qwen2.5-0.5B-Instruct

Standard library only (http.server); the page is embedded below. Data from ~/gramlab-data (see local.py).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import webbrowser
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .local import load, data_dir

STATE = {"runner": None, "chat": None, "system": None, "writer_name": None, "lock": threading.Lock(), "ask_lock": threading.Lock()}


def remount(name, path, weight, tier):
    """Hot-swap a shard that changed (library, chat facts); full reload only if the index cannot do it."""
    with STATE["lock"]:
        chat = STATE["chat"]
        ok = False
        if chat is not None:
            with STATE["ask_lock"]:
                try:
                    ok = chat.remount_shard(name, path, weight, tier)
                except Exception:
                    ok = False
        if not ok:
            STATE["chat"] = None


from .chat import _reg_title


def remount_modules():
    """Mount / unmount module shards according to the registry on the live index; full reload if that fails."""
    from . import modules as mod
    d = data_dir()
    with STATE["lock"]:
        chat = STATE["chat"]
        if chat is None:
            return
        try:
            from ..retrieval import BM25Index, MultiIndex
            if not isinstance(chat.index, MultiIndex):
                raise RuntimeError("single index")
            with STATE["ask_lock"]:
                want = {f"mod:{name}": (path, w, t) for name, path, w, t, _dom in mod.enabled_shards(d)}
                have = {s[0] for s in chat.index.shards if s[0].startswith("mod:")}
                for name in have - set(want):
                    chat.index.unmount(name)
                for name, (path, w, t) in want.items():
                    chat.index.remount(name, BM25Index.load(str(path)), w, t)
                chat.refresh_titles()                 # tail shards only — a full walk of 7.9M titles took minutes per remount
        except Exception:
            STATE["chat"] = None


def ensure_loaded(writer=None):
    with STATE["lock"]:
        if STATE["chat"] is None or (writer and writer != STATE["writer_name"]):
            STATE["chat"], STATE["system"] = load(writer=writer or None)
            STATE["writer_name"] = writer or None
            from . import rerank
            from .tables import Tables
            STATE["chat"].tables = Tables(data_dir())
            STATE["chat"].picker = rerank.load(data_dir()); print(f"article picker: {'on' if STATE['chat'].picker else 'not installed'}", flush=True)
            from . import live, reader
            STATE["chat"].span_reader = reader.load(data_dir()); print(f"answer reader: {'on' if STATE['chat'].span_reader else 'not installed'}", flush=True)
            from . import reading
            lab = reading.attach(STATE["chat"], data_dir()); print(f"reading: {lab or 'usual'}", flush=True)
            if STATE.get("gym"): STATE["gym"].reading = lab; STATE["gym"].picker = rerank.label(STATE["chat"].picker)
            try:
                STATE["chat"].live = live.Live(data_dir())
            except Exception as e:
                STATE["chat"].live = None; print(f"[live] off: {e}", flush=True)
            bm = getattr(STATE["chat"], "bm25", None)
            if bm is not None and hasattr(bm, "warm"):
                print("warming the title index (about a minute for full Wikipedia)...", flush=True)
                bm.warm(log=print)
    return STATE["chat"], STATE["system"]


def _has(mod):
    import importlib.util
    try:
        return importlib.util.find_spec(mod) is not None
    except Exception:
        return False


def status_payload():
    chat, system = ensure_loaded()
    d = data_dir()
    comps = []
    if system:
        for c in system.components:
            comps.append({"name": c.name, "version": c.version, "reads": list(c.reads), "writes": c.writes,
                          "benchmark": c.benchmark_name, "value": c.benchmark_value, "date": c.benchmark_date})
    return {"data_dir": str(d), "models": system is not None, "index": chat.index is not None,
            "index_size": len(chat.index) if chat.index else 0, "retriever": type(chat.index).__name__ if chat.index else None, "wordnet": chat.wn is not None, "picker": getattr(chat, "picker", None) is not None,
            "writer": STATE["writer_name"], "torch": _has("torch"), "span_reader": getattr(chat, "span_reader", None) is not None, "live": (lambda l: l.status() if l else None)(getattr(chat, "live", None)), "components": comps, "opts": chat.opts}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", ctype + "; charset=utf-8"); self.send_header("Content-Length", str(len(data)))
        self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, PAGE.encode("utf-8"), "text/html")
        if self.path == "/api/status":
            return self._send(200, status_payload())
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0)); body = json.loads(self.rfile.read(n) or b"{}")
        try:
            if self.path == "/api/ask":
                chat, _ = ensure_loaded()
                t = time.time(); STATE["last_user"] = t
                before = dict(getattr(chat, "turn", None) or {})
                STATE["asking"] = STATE.get("asking", 0) + 1          # the exam waits as long as somebody waits for an answer, and two minutes more
                try:
                    with STATE["ask_lock"]:
                        a = chat.ask(body["question"], **{k: v for k, v in body.get("opts", {}).items()})
                finally: STATE["asking"] -= 1; STATE["last_user"] = time.time()
                if STATE.get("board"):
                    from . import workboard
                    workboard.from_chat(STATE["board"], body["question"], a, bool((body.get("opts") or {}).get("live")))
                if a.qtype == "complaint" and before.get("question"):
                    from . import learn                      # "that is wrong" typed in the chat is a 👎 on the previous answer
                    learn.log(data_dir(), {"kind": "down", "question": before["question"], "title": before.get("title", ""), "why": "said in chat"})
                return self._send(200, {"text": a.text, "kind": a.kind, "qtype": a.qtype, "title": a.title, "why": a.why,
                                        
                                        "seconds": round(time.time() - t, 2)})
            if self.path == "/api/board":
                if not STATE.get("gate"):
                    return self._send(200, {"error": "still loading"})
                if body.get("action") == "look":                  # look on Kaggle now, not in six hours
                    STATE["gate"].state["now"] = True
                return self._send(200, {**STATE["board"].status(), "gate": {k: v for k, v in STATE["gate"].state.items() if k not in ("before", "mark")}})
            if self.path == "/api/gym":
                g = STATE.get("gym"); act = body.get("action", "status")
                if g is None:
                    return self._send(503, {"error": "still loading"})
                if act in ("start", "stop"):
                    g.switch(act == "start")
                if act == "export":
                    g.start_export(); g.switch(True)
                if act == "reading":                                  # how widely is read; the exam follows by itself
                    from . import reading
                    reading.save(data_dir(), body.get("config"))
                    if STATE.get("chat") is not None:
                        with STATE["ask_lock"]: g.reading = reading.attach(STATE["chat"], data_dir())
                if act == "picker":                                   # {"which": "new"} fetches the one taught on Kaggle, {"which": "old"} goes back; the exam follows
                    from . import rerank
                    def swap(old=body.get("which") == "old"):
                        try:
                            g.state["picker"] = "going back" if old else "fetching"; rerank.back(data_dir()) if old else rerank.fetch(data_dir()); p = rerank.load(data_dir())
                            if p is None: raise ValueError("it could not be loaded")
                            with STATE["ask_lock"]: STATE["chat"].picker = p; g.picker = rerank.label(p)
                            g.state["picker"] = "in use: " + (g.picker or "the former one")
                        except Exception as e: g.state["picker"] = f"{type(e).__name__}: {e}"[:300]
                        g.save()
                    threading.Thread(target=swap, daemon=True).start()
                if act == "pools":
                    g.state["pools"] = {"on": True, "cursor": 0, "n": max(5, min(5000, int(body.get("n", 1000))))}; g._pool = None; g.switch(True)
                if act == "import":
                    return self._send(200, {"added": g.add((body.get("items") or [])[:5000])})
                if act == "pairs":
                    from .gym import read
                    return self._send(200, {"pairs": read(g.dir / "pairs.jsonl")})
                return self._send(200, g.status(int(body.get("examples", 6))))
            if self.path == "/api/datasets":
                from . import datasets as ds
                act, d, name = body.get("action", "list"), data_dir(), body.get("name")
                try:
                    if act == "query":
                        return self._send(200, ds.query(d, name, str(body.get("sql", "")), limit=max(1, min(5000, int(body.get("limit", 1000))))))
                    if act == "csv":
                        return self._send(200, ds.as_csv(d, name, str(body.get("sql", ""))))
                except ValueError as e:
                    return self._send(200, {"error": str(e)})
                if act == "collect":
                    ds.start(d, [name] if name else list(ds.RECIPES))
                return self._send(200, {"datasets": ds.listing(d), "folder": str(ds.root(d))})
            if self.path == "/api/market":
                # an announcement -> what similar ones did (impact.py): {action: verdict | mark, kind, value, previous, target, day, days}
                from . import impact
                m = impact.load(data_dir()); k = max(1, min(20, int(body.get("days") or 1))); kind = str(body.get("kind") or "")
                if body.get("action") == "mark":
                    return self._send(200, {x: m.mark(kind, x, k) for x in (body.get("series") or ["y2", "y10", "dollar", "wti"]) if x in m.days})
                day = str(body.get("day") or time.strftime("%Y-%m-%d")); num = lambda v: None if v in (None, "") else float(v)
                e = {"day": day, "kind": kind, "about": day[:7], "value": num(body.get("value")), "previous": num(body.get("previous")), "target": num(body.get("target"))}; e["surprise"] = m.surprise(e)
                kinds = [q for q in ([kind] + list(body.get("also") or [])) if q]
                return self._send(200, {"event": e, "before": m.sheet(day), "sizes": [z for z in (m.size(x, day, kinds) for x in m.days) if z], "unit": m.moves, "markets": [m.verdict(e, x, k) for x in m.days] if kind and e["value"] is not None else []})
            if self.path == "/api/predict":
                from . import predroom
                return self._send(200, predroom.handle(data_dir(), body))
            if self.path == "/api/relate":
                from . import relroom as rr
                act, d, name, y = body.get("action", "list"), data_dir(), str(body.get("table") or rr.SURVEY), str(body.get("outcome", ""))
                try:
                    if act == "columns":
                        return self._send(200, rr.columns(d, name))
                    if act == "result":
                        return self._send(200, rr.result(d, name, y) or {"none": True})
                    if act == "scan":
                        rr.scan(d, name, [y] if y else [k for k in rr.OUTCOMES]); return self._send(200, dict(rr.JOB))
                    if act == "idea":
                        return self._send(200, rr.idea(d, name, str(body.get("factor", "")), y, str(body.get("way", "any")), body.get("note", "")))
                    if act == "case":
                        return self._send(200, rr.case(d, name, y, body.get("values") or {}, str(body.get("medicines", ""))))
                    if act == "upload":
                        return self._send(200, rr.save_table(d, body.get("name", "table"), str(body.get("text", ""))))
                    if act == "places":
                        rr.set_places(d, name, body.get("places") or {}); return self._send(200, rr.columns(d, name))
                    return self._send(200, rr.overview(d))
                except ValueError as e:
                    return self._send(200, {"error": str(e)})
            if self.path == "/api/teach_batch":
                # teacher loop: [{question, type?, subject?, attribute?, expected_title?}] → how each was read and routed,
                # confidence, and whether a given label was accepted (verified against the index) into the bank
                from .bank import get_bank, templatize
                chat, _ = ensure_loaded(None)
                d = data_dir()
                out = []
                with STATE["ask_lock"]:
                    for item in (body.get("items") or [])[:500]:
                        qq = (item.get("question") or "").strip()
                        if not qq:
                            continue
                        try:
                            u, p, why = chat.route(qq)
                        except Exception as e:
                            out.append({"question": qq, "error": str(e)}); continue
                        pr = dict(getattr(chat, "last_parse", {}))
                        row = {"question": qq, "read": pr, "title": (p or {}).get("title", "") if p else "", "why": why}
                        lab_t, lab_s = item.get("type"), (item.get("subject") or "").strip()
                        if lab_t and lab_s:
                            from .bank import canon_attr as _ca
                            agree = pr.get("type") == lab_t and (pr.get("subject") or "").lower() == lab_s.lower() and _ca(pr.get("attribute") or "") == _ca(item.get("attribute") or "")
                            row["agree"] = agree
                            exp = (item.get("expected_title") or "").strip()
                            if exp:
                                row["title_ok"] = exp.lower() == str(row["title"]).lower()
                            if not agree:
                                known = chat._title.get(lab_s.lower()) is not None or bool(chat.by_name(lab_s, limit=1))
                                tpl = templatize(qq, lab_s)
                                if known and ("X" in tpl.split() or "x" in tpl.split()):
                                    get_bank(d).add(tpl, lab_t, item.get("attribute") or "", note="teacher")
                                    row["learned"] = tpl
                                else:
                                    row["rejected"] = "subject unknown to the index" if not known else "subject not in question"
                        out.append(row)
                learn_mod = __import__("gramlab.system.learn", fromlist=["log"])
                learn_mod.log(d, {"kind": "teach_batch", "n": len(out), "learned": sum(1 for r in out if r.get("learned")), "agree": sum(1 for r in out if r.get("agree"))})
                return self._send(200, {"items": out, "bank": get_bank(d).stats()})
            if self.path == "/api/backup":
                from . import backup as bk
                from . import modules as mod
                act = str(body.get("action", "list"))
                d = data_dir()
                if act == "create":
                    return self._send(200, bk.create(d, label=re.sub(r"[^A-Za-z0-9-]+", "-", str(body.get("label", "")))[:20]))
                if act == "restore":
                    name = str(body.get("name", ""))
                    with (STATE["runner"].lock if STATE.get("runner") else STATE["lock"]):
                        r = bk.restore(d, name)
                        # rebuild the module shards from the restored records, then mount them
                        for mname in mod.load_registry(d):
                            try:
                                mod.build(d, mname)
                            except Exception as e:
                                r.setdefault("build_errors", []).append(f"{mname}: {e}")
                    remount_modules()
                    return self._send(200, r)
                if act == "copy":
                    return self._send(200, bk.copy_latest(d, str(body.get("to", ""))))
                return self._send(200, {"backups": bk.listing(d)})
            if self.path == "/api/portable":
                from . import portable as pt
                from .version import rev as _rev
                if body.get("action") == "start":
                    try:
                        pt.start(data_dir(), str(body.get("to", "")), STATE["runner"].lock if STATE.get("runner") else STATE["lock"], _rev(), verify=bool(body.get("verify")))
                    except ValueError as e:
                        return self._send(200, {"error": str(e)})
                return self._send(200, dict(pt.JOB))
            if self.path == "/api/projects":
                # focused permanent collector (project.py): create / set / start / stop / step / feedback / status
                from . import project as prj
                d = data_dir(); act = body.get("action", "list"); name = (body.get("name") or "").strip()
                if act == "list":
                    return self._send(200, {"projects": prj.list_projects(d)})
                if not name:
                    return self._send(400, {"error": "name required"})
                pr = prj.Project(d, name)
                if act == "create":
                    seeds = body.get("seeds") or []
                    if isinstance(seeds, str):
                        seeds = [x.strip() for x in re.split(r"[,;\n]|\s+-\s+", seeds) if x.strip()]
                    pr.state["seeds"] = list(dict.fromkeys(pr.state["seeds"] + seeds))
                    extra = body.get("domains") or []
                    if isinstance(extra, str):
                        extra = [x.strip().lower() for x in re.split(r"[,;\s]+", extra) if x.strip()]
                    pr.state["domains"] = list(dict.fromkeys(pr.state["domains"] + extra))
                    for k in ("threshold", "delay", "max_pages"):
                        if body.get(k) not in (None, ""):
                            pr.state[k] = type(pr.state[k])(body[k])
                    for k in ("exclude", "must", "topic_words", "also"):
                        v = body.get(k)
                        if v is not None:
                            if isinstance(v, str):
                                v = [x.strip() for x in re.split(r"[,;\n]", v) if x.strip()]
                            pr.state[k] = v
                    for b in body.get("books") or []:
                        pr.state["mode"] = "list"; pr.add_book(b["url"], b.get("license", ""), b.get("only", ""))
                    if body.get("list_page") or body.get("titles"):       # a reading list: these articles, whole, no topic gate
                        pr.state["mode"] = "list"
                        if body.get("list_page"):
                            pr.state["list_page"] = body["list_page"]
                        titles = body.get("titles") or []
                        pr.add_titles([t for t in (titles.split("\n") if isinstance(titles, str) else titles)], why=str(body.get("why", "by hand")))
                    pr.save()
                elif act in ("start", "stop"):
                    pr.state["enabled"] = act == "start"; pr.log("switched " + ("on" if act == "start" else "off")); pr.save()
                    if act == "start" and STATE.get("runner"):
                        STATE["runner"].start()
                elif act == "step":
                    lk = STATE["runner"].lock if STATE.get("runner") else STATE["lock"]
                    with lk:
                        r = pr.step()
                    remount_modules()
                    return self._send(200, {"step": r, "status": pr.status()})
                elif act == "feedback":
                    pr.feedback(body.get("url", ""), bool(body.get("good")))
                    remount_modules()
                elif act == "add_seed":
                    sd = (body.get("seed") or "").strip()
                    if sd and sd not in pr.state["seeds"]:
                        pr.state["seeds"].append(sd); pr.log(f"seed added: {sd}"); pr.save()
                elif act == "build":
                    pr.build(); remount_modules()
                elif act == "rejudge":
                    with STATE["runner"].lock:
                        r = pr.rejudge()
                    remount_modules()
                    return self._send(200, {"rejudge": r, "status": pr.status()})
                elif act == "reset_learning":
                    pr.state["vocab"] = {}; pr.state["negative"] = {}; pr.state.pop("pending", None); pr.state["learn_pages"] = 0
                    pr.log("learned terms reset"); pr.save()
                return self._send(200, {"status": pr.status()})
            if self.path == "/api/summarize_text":
                # role-based extract of one pasted/uploaded text (claim + support + keywords), every score shown
                from .summarizer import default_scorer, summarize_text
                chat, _ = ensure_loaded(None)
                with STATE["ask_lock"]:
                    sc = getattr(chat, "summarizer", None) or default_scorer(getattr(chat, "models_dir", None)); chat.summarizer = sc
                r = summarize_text(str(body.get("text", ""))[:200000], sc, k=max(1, min(10, int(body.get("k", 3)))), title=str(body.get("title", "")))
                r["scorer"] = "trained" if sc.idf else "prior"
                r.pop("sents", None); r.pop("para_of", None)
                mode = str(body.get("mode", "auto"))
                fr = r.get("frames") or {}
                r["mode"] = "frames" if (mode == "frames" or (mode == "auto" and fr.get("frame"))) else ("extract" if mode == "extract" else "condensed")
                r["summary"] = fr.get("frame") if r["mode"] == "frames" else (r["abstract"] if r["mode"] == "extract" else r["condensed"]["abstract"])
                return self._send(200, r)
            if self.path == "/api/add":
                # your own material: paste text, or a Wikipedia title/URL; indexed into bm25_user and reloaded at once
                from . import library as lib
                d = data_dir()
                try:
                    if body.get("wiki") or body.get("url"):
                        title, text, src = lib.fetch_url(body.get("url") or body.get("wiki"))
                    else:
                        title, text, src = (body.get("title") or "").strip(), (body.get("text") or "").strip(), body.get("source", "pasted")
                        if not title or len(text.split()) < 5:
                            return self._send(400, {"error": "need a title and some text"})
                    info = lib.add_document(d, title, text, src)
                    extra = {}
                    if body.get("project"):
                        from . import project as prj
                        extra["project"] = prj.Project(d, body["project"]).ingest(title, text, src)
                    chat, _ = ensure_loaded(None)
                    if body.get("question") and getattr(chat, "memory", None):
                        from .questions import understand
                        extra["remembered"] = chat.memory.remember(body["question"], title, understand(body["question"]).subject or "")
                except Exception as e:
                    return self._send(400, {"error": f"{type(e).__name__}: {e}"})
                remount("user", d / "bm25_user", 1.3, 1)       # seconds, not a full reload
                return self._send(200, {"added": title, "words": len(text.split()), "source": src, **info, **extra})
            if self.path == "/api/modules":
                from . import modules as mod
                d = data_dir()
                try:
                    act = body.get("action", "list")
                    if act == "scan":
                        found = mod.scan(d, body.get("path", ""))
                        for r in found:
                            mod.build(d, r["name"])
                    elif act == "set":
                        mod.set_options(d, body["name"], **{k: body.get(k) for k in ("enabled", "tier", "weight", "domain", "chunk_words", "date", "notes")})
                    elif act == "build":
                        mod.build(d, body["name"])
                    elif act == "remove":
                        mod.remove(d, body["name"])
                    elif act == "upload":
                        # a zip (one or many module folders) or a single .jsonl, sent from the browser as base64;
                        # unpacked under <data>/modules/, scanned, built, and mounted without a restart
                        found = mod.upload(d, body.get("filename", "upload.zip"), body.get("data_b64", ""), body.get("name", ""))
                        for r in found:
                            mod.build(d, r["name"])
                    if act != "list":
                        remount_modules()
                    return self._send(200, {"modules": mod.load_registry(d), "found": [r["name"] for r in found] if act in ("scan", "upload") else []})
                except Exception as e:
                    return self._send(400, {"error": f"{type(e).__name__}: {e}", "modules": mod.load_registry(d)})
            if self.path == "/api/feedback":
                # learning from chat (learn.py): up / down / pick (this article was right) / fact (teach a sentence)
                from . import learn
                from .questions import understand
                d = data_dir(); kind = body.get("kind"); q = body.get("question", "")
                chat, _ = ensure_loaded(None)
                subj = understand(q).subject or "" if q else ""
                if kind == "pick" and body.get("title"):
                    r = chat.memory.remember(q, body["title"], subj) if getattr(chat, "memory", None) else {}
                    learn.log(d, {"kind": "pick", "question": q, "title": body["title"], "subject": subj})
                    return self._send(200, {"learned": r})
                if kind == "down":
                    learn.log(d, {"kind": "down", "question": q, "title": body.get("title", ""), "why": body.get("why", "")})
                    if getattr(chat, "memory", None) and str(body.get("why", "")).startswith("learned"):
                        chat.memory.forget(question=q)             # a learned answer that was wrong is unlearned
                    return self._send(200, {"logged": True})
                if kind == "up":
                    learn.log(d, {"kind": "up", "question": q, "title": body.get("title", "")})
                    if body.get("title") and getattr(chat, "memory", None):
                        chat.memory.remember(q, body["title"], subj)
                    return self._send(200, {"logged": True})
                if kind == "fact":
                    page = None
                    src = (body.get("source") or "").strip()
                    if re.match(r"https?://", src):
                        # a source URL is fetched, stored in the personal shard (so the whole page is searchable and
                        # synthesis can read it) and used to verify the fact: the fact's content words must be on the page
                        from . import library as lib
                        try:
                            title, text, src2 = lib.fetch_url(src)
                            info = lib.add_document(d, title, text, src2)
                            remount("user", d / "bm25_user", 1.3, 1)
                            page = {"title": title, "words": len(text.split()), **info}
                            if q and getattr(chat, "memory", None):
                                # the question you were asking when you gave the link: next time it reads this page
                                page["remembered"] = chat.memory.remember(q, title, subj)
                            if body.get("project"):
                                from . import project as prj
                                page["project"] = prj.Project(d, body["project"]).ingest(title, text, src2)
                                remount_modules()
                        except Exception as e:
                            page = {"error": f"{type(e).__name__}: {e}"}
                    with STATE["ask_lock"]:
                        j = learn.teach(d, body.get("text", ""), body.get("subject", ""), src, bool(body.get("confirm")), index=chat.index, page_text=(None if not page or "error" in page else text))
                    if page:
                        j["page"] = page
                    if j.get("ok"):
                        remount("chat", data_dir() / "bm25_chat", 1.1, 3)
                    return self._send(200, j)
                if kind == "list":
                    qm = getattr(chat, "memory", None)
                    return self._send(200, {"facts": learn.read_facts(d), "queries": qm.data["queries"] if qm else {}, "subjects": qm.data["subjects"] if qm else {}, "bad_edges": qm.data.get("bad_edges", []) if qm else [], "feedback": learn.read_log(d, 30)})
                if kind == "forget_fact":
                    info = learn.forget_fact(d, body.get("text", ""))
                    remount("chat", d / "bm25_chat", 1.1, 3)
                    return self._send(200, info)
                return self._send(400, {"error": "kind: up | down | pick | fact | list | forget_fact"})
            if self.path == "/api/library":
                from . import library as lib
                return self._send(200, {"documents": lib.read_docs(data_dir())})
            if self.path == "/api/forget":
                from . import library as lib
                info = lib.forget(data_dir(), body.get("title", ""))
                remount("user", data_dir() / "bm25_user", 1.3, 1)
                return self._send(200, info)
        except Exception as e:
            import traceback
            tb = traceback.format_exc().strip().splitlines()
            return self._send(500, {"error": f"{type(e).__name__}: {e}", "where": tb[-6:-1]})
        return self._send(404, {"error": "not found"})


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>gramlab</title>
<style>
:root{--bg:#0f1115;--panel:#171a21;--line:#262b36;--fg:#e6e8ee;--mut:#8a93a6;--acc:#5aa9ff;--ok:#4cc38a;--warn:#f5a524;--bad:#ef6b6b}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--fg);height:100vh}
main{display:flex;flex-direction:column;overflow:hidden;height:100vh}
h1{font-size:16px;margin:0 0 12px}h2{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--mut);margin:18px 0 8px}
label.row{display:flex;align-items:center;gap:8px;padding:4px 0;cursor:pointer}label.row small{color:var(--mut);margin-left:auto}
input[type=range]{width:100%}input[type=text],textarea,select{width:100%;background:#0b0d12;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:8px}
button{background:var(--acc);color:#061021;border:0;border-radius:6px;padding:8px 14px;font-weight:600;cursor:pointer}button.ghost{background:transparent;color:var(--acc);border:1px solid var(--line)}
nav{display:flex;gap:4px;border-bottom:1px solid var(--line);padding:8px 16px}nav button{background:transparent;color:var(--mut);font-weight:500}nav button.on{color:var(--fg);border-bottom:2px solid var(--acc);border-radius:0}
section{display:none;flex:1;overflow:auto;padding:16px}section.on{display:flex;flex-direction:column}
#log{flex:1;overflow:auto;display:flex;flex-direction:column;gap:12px;padding-bottom:12px}.msg{max-width:860px;padding:10px 14px;border-radius:10px;background:var(--panel);border:1px solid var(--line);white-space:pre-wrap}
.msg.you{align-self:flex-end;background:#1d2a3d}.tag{font-size:11px;color:var(--mut);margin-bottom:4px}.tag b{color:var(--acc)}
.dir-reversed{color:var(--bad)}
.ask{display:flex;gap:8px;margin-top:8px}.ask input{flex:1}
#chat .ask{max-width:860px;width:100%;margin:12px auto 28px;gap:10px}#chat .ask input{font-size:17px;padding:14px 18px;border-radius:12px;border:1px solid var(--acc);background:var(--panel)}#chat .ask button{font-size:15px;padding:0 22px;border-radius:12px}
.fb{margin-top:8px;font-size:12px}.fb summary{cursor:pointer;color:var(--mut)}#sys{margin-left:auto;align-self:center;font-size:12px}#library>*,#system>*,#data>*{flex:none}
table{border-collapse:collapse;width:100%;font-size:12px}td,th{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}th{color:var(--mut);font-weight:500}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px}.card h3{margin:0 0 8px;font-size:13px}
.pill{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11px;background:#0b0d12;border:1px solid var(--line);margin:1px}.pill.on{border-color:var(--ok);color:var(--ok)}.pill.off{color:var(--mut)}
.mut{color:var(--mut)}code{background:#0b0d12;padding:1px 4px;border-radius:4px}
.fb button{margin-right:4px}.fb input{margin:0 4px;font-size:12px}
</style></head><body>
<main>
 <nav><button class="on" data-t="chat">Chat</button><button data-t="analyze">Summarize</button><button data-t="data">Data</button><button data-t="relate">Relations</button><button data-t="predict">Predict</button><button data-t="library">Library</button><button data-t="system">System</button><span id="sys" class="mut" role="status"></span></nav>
 <section id="chat" class="on">
  <div id="log"></div>
  <div class="ask"><input type="text" id="q" placeholder="Ask a question" aria-label="question"><button id="send">Ask</button></div>
  <label class="mut" style="display:block;text-align:center;margin:-18px 0 14px;font-size:12px"><input type="checkbox" id="o_live" checked> also read Wikipedia online (sends the words of the question, never questions about yourself)</label>
 </section>
 <section id="system">
  <p class="mut">The system asks itself 10,000 real questions with known answers, grades each answer, and sorts the failures by cause. It pauses while you chat and continues after a restart. The held-out score is the honest one: those 400 questions are never learned from.</p>
  <div class="ask"><button id="gy_go">Start</button><button id="gy_stop">Stop</button><button id="gy_ref">Refresh</button><span id="gy_t" class="mut"></span></div>
  <details id="wb" open style="margin:10px 0"><summary><b>Work board</b> <span class="mut">what the tools leave for each other</span></summary><div id="wb_o" style="margin-top:6px"></div></details>
  <div id="gy_out"></div>
  <h3>Add your own questions</h3>
  <p class="mut">One per line: question | correct answer. They are asked first.</p>
  <textarea id="gy_txt" rows="3" style="width:100%" placeholder="what is the normal resting heart rate for adults | 60 to 100"></textarea>
  <div><button id="gy_add">Add</button> <span id="gy_at" class="mut"></span></div>
  <h3 style="margin-top:22px">Backup</h3>
  <p class="mut">Everything you and the collector added. Made by itself every 6 hours; the newest 12 are kept.</p>
  <div><button id="bk_create">Back up now</button></div>
  <div id="bk_list" class="mut" style="margin-top:6px"></div>
  <h3 style="margin-top:22px">Copy to USB</h3>
  <p class="mut">A complete copy with its own start file. It runs on another Windows computer with nothing installed. Run it again to refresh the copy.</p>
  <div class="row"><input type="text" id="pt_to" value="D:\\" style="width:220px" aria-label="drive or folder"> <button id="pt_go">Copy to USB</button> <span id="pt_s" class="mut"></span></div>
 </section>
 <style>#relate>*{flex:none}#relate select{width:auto;max-width:340px}#relate .row{display:flex;flex-wrap:wrap;gap:10px;align-items:flex-end}#relate .row>span{padding-bottom:9px}#relate input[type=number]{background:#0b0c10;color:inherit;border:1px solid #2a2d38;border-radius:6px;padding:8px;font:inherit}#relate input[type=text]{width:360px;max-width:100%}#relate #rl_cf label{display:block;min-width:150px}#relate tr[data-i]:hover td{background:#171a22}</style>
 <section id="relate">
  <p class="mut">Finds which factors go together with an outcome, tests each link on other people, and says which links are really explained by something else. Links are not proof of cause, and nothing here is medical advice.</p>
  <div class="row"><label>Table <select id="rl_t"></select></label> <label>Outcome <select id="rl_y"></select></label> <button id="rl_go">Find relations</button> <button id="rl_all">All main outcomes</button> <label class="mut">Own table (CSV) <input type="file" id="rl_f" accept=".csv,.tsv,.txt"></label></div>
  <div id="rl_s" class="mut" style="margin:6px 0" role="status"></div>
  <div id="rl_out" style="overflow:auto"></div>
  <details id="rl_ideas" open style="margin-top:20px"><summary><b>Test my hypothesis</b></summary>
   <div class="row" style="margin-top:8px"><select id="rl_x" aria-label="factor"></select> <span>goes with</span> <select id="rl_w" aria-label="direction"><option value="higher">higher</option><option value="lower">lower</option><option value="any">a different</option></select> <span id="rl_yw"></span> <button id="rl_i">Test</button></div>
   <div id="rl_il" style="margin-top:8px"></div></details>
  <details id="rl_case" style="margin-top:20px"><summary><b>One case: which relations can apply here</b></summary>
   <p class="mut">Fill in what is known, leave the rest empty. Search the outcome first.</p><div id="rl_cf" class="row" style="flex-wrap:wrap"></div>
   <div class="row" style="margin-top:6px"><input type="text" id="rl_m" size="44" placeholder="medicines, comma-separated: prednisone, ibuprofen" aria-label="medicines"> <button id="rl_c">Explain this case</button></div><div id="rl_co" style="margin-top:8px"></div></details>
  <details id="rl_pl" style="margin-top:20px"><summary><b>Order of events</b></summary>
   <p class="mut">A link is corrected only for things that come before it. Check the guess for your own table: it is an assumption that changes the results.</p><div id="rl_pt" style="overflow:auto"></div></details>
 </section>
 <style>#predict>*{flex:none}#predict select{width:auto;max-width:340px}#predict .row{display:flex;flex-wrap:wrap;gap:12px;align-items:flex-end}#predict label[hidden]{display:none!important}#predict label{display:flex;flex-direction:column;gap:3px}#predict .chk{display:inline-flex;flex-direction:row;gap:5px;align-items:center;margin:2px 14px 2px 0}#predict .chk input{width:auto}#pr_out td.n,#pr_out th.n{text-align:right;font-variant-numeric:tabular-nums}#pr_out .bar{height:8px;background:#5b8def;border-radius:4px;min-width:1px}#pr_out .w{border-left:3px solid #d9a13b;padding:4px 10px;margin:6px 0}</style>
 <section id="predict">
  <p class="mut">Give it a table with known answers. It trains several methods, tests them on rows they have not seen, mixes the best and predicts the rows without an answer. For competitions and for your own work. Everything stays on this computer.</p>
  <div class="row"><label>Table with answers <select id="pr_t"></select></label> <label>What to predict <select id="pr_y"></select></label> <label>New cases to predict (optional) <select id="pr_n"></select></label> <button id="pr_go">Train</button></div>
  <div class="row" style="margin-top:8px"><label class="mut">Add a table (CSV) <input type="file" id="pr_f" accept=".csv,.tsv,.txt" multiple></label></div>
  <details style="margin-top:8px"><summary>Columns and test</summary>
   <p class="mut">Take the tick away from columns that would not be known when you predict.</p><div id="pr_c"></div>
   <div class="row" style="margin-top:8px"><label>Rows that belong together (same person, same shop) <select id="pr_g"></select></label> <label>Time column (always test on later rows) <select id="pr_o"></select></label> <label>Time limit, minutes <select id="pr_m"><option>5</option><option selected>15</option><option>45</option><option>120</option></select></label></div></details>
  <div id="pr_s" class="mut" style="margin:8px 0" role="status"></div>
  <div id="pr_out" style="overflow:auto"></div>
  <details id="mk" style="margin-top:20px"><summary><b>Market news: what to expect</b></summary>
   <p class="mut">US yields and currencies. How large the next day's move will be can be told better than by a usual year; which way it goes mostly cannot, and it says so. An analysis, not advice to buy or sell.</p>
   <div class="row"><label>News <select id="mk_k"><option value="">an ordinary day</option><option value="cpi">US inflation, 12 months, %</option><option value="jobs">US jobs, thousands</option><option value="unemployment">US unemployment, %</option><option value="fed">Fed decision, change in basis points</option></select></label> <label>Announced value <input type="text" id="mk_v" size="8" placeholder="3.4"></label> <label>Month before <input type="text" id="mk_p" size="8" placeholder="3.7"></label> <label id="mk_tl" hidden>New target, upper end, % <input type="text" id="mk_g" size="8" placeholder="4.25"></label> <label>Day <input type="date" id="mk_d"></label> <button id="mk_go">Show</button></div>
   <div id="mk_o" style="margin-top:8px;overflow:auto"></div></details>
  <details id="pr_old" open style="margin-top:16px"><summary><b>Finished runs</b></summary><div id="pr_l" style="margin-top:6px"></div></details>
 </section>
 <section id="data">
  <p class="mut">Tables for your own analysis, kept apart from the articles the chat reads. Each one comes from its publisher, with the licence checked. An update replaces the old data only if every check passes.</p>
  <div><button id="ds_all">Collect or update all</button> <span id="ds_t" class="mut"></span></div>
  <div id="ds_cards" class="grid" style="margin-top:12px"></div>
  <div id="ds_room" style="display:none;margin-top:18px">
   <h3 id="ds_name"></h3><div id="ds_info" class="mut"></div>
   <div id="ds_tables" style="margin:8px 0"></div>
   <div id="ds_ex" class="acts"></div>
   <textarea id="ds_sql" rows="3" style="width:100%;margin-top:8px;font-family:monospace" spellcheck="false" aria-label="query"></textarea>
   <div><button id="ds_run">Run</button> <button id="ds_csv">Download CSV</button> <span id="ds_qt" class="mut"></span></div>
   <div id="ds_chart"></div><div id="ds_out" style="overflow:auto;max-height:460px;margin-top:8px"></div>
  </div>
 </section>
 <section id="library">
  <h3 style="margin-top:0">Add an article</h3>
  <div class="ask"><input type="text" id="lib_wiki" placeholder="Wikipedia title, or the address of a page or PDF"><button id="lib_fetch">Add</button></div>
  <details style="margin-top:8px"><summary class="mut">or paste a text</summary><input type="text" id="lib_title" placeholder="title" style="margin:6px 0"><textarea id="lib_text" rows="6" placeholder="text"></textarea><button id="lib_add">Add text</button></details>
  <div id="lib_s" class="mut" style="margin-top:6px" role="status"></div>
  <details style="margin-top:14px"><summary><b>My articles</b> <span id="lib_n" class="mut"></span></summary><div id="lib_list" class="mut" style="margin-top:6px"></div></details>
  <details style="margin-top:14px"><summary><b>Learned from the chat</b></summary><div id="learned" class="mut" style="margin-top:6px"></div></details>
  <h3 style="margin-top:22px">Topics collected by themselves</h3>
  <p class="mut">A topic that is on looks for articles on Wikipedia and allowed sites, slowly and only where it is permitted.</p>
  <div class="ask"><input type="text" id="pj_name" placeholder="topic name, e.g. nyc-housing" style="max-width:240px"><input type="text" id="pj_seeds" placeholder="what to look for, separated by commas"><button id="pj_create">Add topic</button></div>
  <details><summary class="mut">Limits for this topic (optional)</summary>
   <div class="ask"><input type="text" id="pj_must" placeholder="a page must mention one of: Brooklyn, Queens"><input type="text" id="pj_exclude" placeholder="skip pages with: strike, election"></div>
   <div class="ask"><input type="text" id="pj_domains" placeholder="other allowed sites: nyc.gov"><input type="text" id="pj_max" placeholder="most pages: 400" style="max-width:160px"></div></details>
  <div id="pj_list" class="mut" style="margin-top:8px">loading…</div>
  <h3 style="margin-top:22px">Collections</h3>
  <p class="mut">Ready-made sets of articles. Take the tick away and the chat no longer reads them.</p>
  <div class="ask"><input type="file" id="mod_file" accept=".zip,.jsonl" multiple aria-label="collection file"><button id="mod_upload">Add a collection (zip or jsonl)</button><span id="mod_up_status" class="mut" style="align-self:center"></span></div>
  <div id="mod_list" class="mut" style="margin-top:8px"></div>
 </section>
 <section id="analyze">
  <p class="mut">Picks the most important sentences of a text. It copies them, it does not write new ones.</p>
  <textarea id="sm_txt" rows="9" placeholder="paste a text"></textarea>
  <div class="row" style="margin:8px 0"><input type="file" id="sm_file" accept=".txt,.md,.text" aria-label="text file"> <label>sentences <select id="sm_k" style="width:auto"><option>2</option><option selected>3</option><option>4</option><option>5</option><option>7</option></select></label> <button id="sm_run">Summarize</button> <span id="sm_t" class="mut"></span></div>
  <div id="sm_out"></div>
 </section>
</main>
<script>
const $=s=>document.querySelector(s);const esc=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{document.querySelectorAll('nav button,section').forEach(x=>x.classList.remove('on'));b.classList.add('on');$('#'+b.dataset.t).classList.add('on')});
$('#sm_file').onchange=e=>{const f=e.target.files[0];if(!f)return;const rd=new FileReader();rd.onload=()=>{$('#sm_txt').value=rd.result;$('#sm_t').textContent=f.name+' · '+rd.result.split(/\s+/).length+' words'};rd.readAsText(f);};
$('#sm_run').onclick=async()=>{const t=$('#sm_txt').value.trim();if(!t)return;$('#sm_t').textContent='…';const r=await post('/api/summarize_text',{text:t,k:+$('#sm_k').value,mode:'extract',title:($('#sm_file').files[0]||{}).name||''});$('#sm_t').textContent='';if(r.error){$('#sm_out').textContent=r.error;return}
 $('#sm_out').innerHTML=`<div class="card" style="max-width:860px"><div>${esc(r.summary)}</div><div class="mut" style="margin-top:8px;font-size:12px">${Math.round(100*(r.summary||'').split(/\s+/).length/Math.max(1,t.split(/\s+/).length))}% of the text${(r.keywords||[]).length?' · '+r.keywords.map(esc).join(', '):''}</div></div>`};
async function status(){try{const s=await (await fetch('/api/status')).json();$('#sys').textContent=s.index?`${s.index_size.toLocaleString()} passages${s.picker&&s.span_reader?'':' · answer reader missing'}`:'no articles found';$('#sys').title=s.data_dir}catch(e){$('#sys').textContent='starting…';setTimeout(status,5000)}}
function add(cls,html){const d=document.createElement('div');d.className='msg '+cls;d.innerHTML=html;$('#log').appendChild(d);$('#log').scrollTop=1e9;return d}
async function post(u,b){return await (await fetch(u,{method:'POST',body:JSON.stringify(b||{})})).json()}
async function modList(reg){try{const r=reg||await post('/api/modules',{action:'list'});const M=r.modules||{},N=Object.keys(M).sort();
 $('#mod_list').innerHTML=N.map(n=>`<div style="margin:3px 0"><label><input type="checkbox" data-n="${esc(n)}" ${M[n].enabled!==false?'checked':''}> ${esc(n.replace(/-/g,' '))}</label> <span class="mut">${(M[n].documents||0).toLocaleString()} articles</span> <button class="ghost" style="padding:1px 8px;font-size:11px" data-r="${esc(n)}">remove</button></div>`).join('')||'none yet';
 $('#mod_list').querySelectorAll('input').forEach(e=>e.onchange=async()=>{const q=await post('/api/modules',{action:'set',name:e.dataset.n,enabled:e.checked});if(q.error)alert(q.error)});
 $('#mod_list').querySelectorAll('[data-r]').forEach(b=>b.onclick=async()=>{if(confirm('Remove the collection '+b.dataset.r+'?'))modList(await post('/api/modules',{action:'remove',name:b.dataset.r}))});
}catch(e){$('#mod_list').textContent=String(e)}}
async function modUpload(){const files=[...$('#mod_file').files];if(!files.length)return;const st=$('#mod_up_status');
 for(const f of files){st.textContent='uploading '+f.name+'…';const b64=await new Promise((res,rej)=>{const r=new FileReader();r.onload=()=>res(r.result.split(',')[1]);r.onerror=rej;r.readAsDataURL(f);});
  const rr=await post('/api/modules',{action:'upload',filename:f.name,data_b64:b64});if(rr.error){alert(rr.error);st.textContent='failed: '+f.name;}else{st.textContent='mounted: '+(rr.found||[]).join(', ');modList(rr);}}}
$('#mod_upload').onclick=modUpload;
async function libList(){try{const r=await post('/api/library',{});$('#lib_n').textContent=(r.documents||[]).length;$('#lib_list').innerHTML=(r.documents||[]).map(d=>`<div>${esc(d.title)} <small>(${d.words} words · ${esc(d.added)} · ${esc(d.source||'pasted')})</small> <button data-f="${esc(d.title)}">remove</button></div>`).join('')||'nothing yet';
 $('#lib_list').querySelectorAll('button').forEach(b=>b.onclick=async()=>{await post('/api/forget',{title:b.dataset.f});libList();});}catch(e){$('#lib_list').textContent=String(e);}}
async function bkList(){try{const r=await post('/api/backup',{action:'list'});const B=r.backups||[];$('#bk_list').innerHTML=B.length?B.slice(0,5).map(b=>`<div style="margin:3px 0">${esc((b.when||b.mtime).slice(0,16))} · ${(b.zipped/1048576).toFixed(0)} MB <button data-bk="${esc(b.name)}" class="bk_restore">restore</button></div>`).join(''):'<div>no snapshot yet</div>';
 document.querySelectorAll('.bk_restore').forEach(b=>b.onclick=async()=>{if(!confirm('Restore '+b.dataset.bk+'? The current state is snapshotted first.'))return;b.textContent='…';const r=await post('/api/backup',{action:'restore',name:b.dataset.bk});alert(r.error?('failed: '+r.error):'Restored. The state before was saved too.');bkList();});}catch(e){$('#bk_list').textContent='backups: '+e;}}
$('#bk_create').onclick=async()=>{$('#bk_create').textContent='…';const r=await post('/api/backup',{action:'create'});$('#bk_create').textContent='Back up now';if(r.error)alert(r.error);bkList()};
let PTW=0;
async function ptShow(r){r=r||await post('/api/portable');const gb=x=>((x||0)/1e9).toFixed(1);$('#pt_s').textContent=r.error||(r.state==='idle'?'':r.state==='running'?`${r.message} … ${r.total?`${gb(r.done)} of ${gb(r.total)} GB`:''}`:`${r.state}: ${r.message}${r.state==='done'?' → '+r.target:''}`);clearTimeout(PTW);if(r.state==='running')PTW=setTimeout(ptShow,3000)}
$('#pt_go').onclick=async()=>ptShow(await post('/api/portable',{action:'start',to:$('#pt_to').value}));
async function pjList(){try{const r=await post('/api/projects',{action:'list'});const P=r.projects||[];const open=new Set([...document.querySelectorAll('.pj details[open]')].map(d=>d.closest('.pj').dataset.n));
 $('#pj_list').innerHTML=P.map(p=>`<div class="pj" data-n="${esc(p.name)}" style="margin:4px 0"><label><input type="checkbox" data-a="${p.enabled?'stop':'start'}" ${p.enabled?'checked':''}> ${esc(p.name.replace(/-/g,' '))}</label> <span class="mut">${p.accepted.toLocaleString()} articles${p.enabled?`, ${p.frontier.toLocaleString()} waiting`:''}${p.last?' · '+esc(p.last):''}</span>${p.pages.length?`<details ${open.has(p.name)?'open':''} style="margin:0 0 4px 22px"><summary class="mut">newest</summary>${p.pages.slice(0,8).map(g=>`<div><a href="${esc(g.url)}" target="_blank" rel="noopener" style="color:var(--acc)">${esc(g.title)}</a> ${p.mode==='list'?'':`<button class="ghost" style="padding:0 6px;font-size:11px" data-a="down" data-u="${esc(g.url)}">does not belong</button>`}</div>`).join('')}</details>`:''}</div>`).join('')||'none yet';
 $('#pj_list').querySelectorAll('[data-a]').forEach(b=>b[b.type==='checkbox'?'onchange':'onclick']=async()=>{const name=b.closest('.pj').dataset.n,a=b.dataset.a;await post('/api/projects',a==='down'?{action:'feedback',name,url:b.dataset.u,good:false}:{action:a,name});pjList()})}catch(e){$('#pj_list').textContent=String(e)}}
async function pjCreate(){const v=k=>$('#pj_'+k).value.trim();if(!v('name')||!v('seeds'))return;const b={action:'create',name:v('name'),seeds:v('seeds')};if(v('domains'))b.domains=v('domains');if(v('max'))b.max_pages=+v('max')||null;if(v('exclude'))b.exclude=v('exclude');if(v('must'))b.must=v('must');const r=await post('/api/projects',b);if(r.error)return alert(r.error);['name','seeds','domains','max','exclude','must'].forEach(k=>$('#pj_'+k).value='');pjList()}
async function learnedList(){try{const r=await post('/api/feedback',{kind:'list'});let h='';
 h+=(r.facts||[]).map(f=>`<div>${f.superseded?'<s>':''}${esc(f.text)}${f.superseded?'</s>':''} <small>(${esc(f.status)}, tier ${f.tier}${f.year?', '+f.year:''}${f.source?', <a href="'+esc(f.source)+'">source</a>':''})</small> <button data-x="${esc(f.text)}">forget</button></div>`).join('')||'<div>no facts yet</div>';
 $('#learned').innerHTML=h;$('#learned').querySelectorAll('button').forEach(b=>b.onclick=async()=>{await post('/api/feedback',{kind:'forget_fact',text:b.dataset.x});learnedList();});}catch(e){$('#learned').textContent=String(e);}}
async function libAdd(body){if(!body.wiki&&!body.text)return;$('#lib_s').textContent='reading…';const r=await post('/api/add',body);$('#lib_s').textContent=r.error||`added “${r.added}” (${r.words.toLocaleString()} words)`;if(!r.error){$('#lib_wiki').value=$('#lib_title').value=$('#lib_text').value='';libList()}}
// ---- Predict
let PRC=[];const prS=t=>$('#pr_s').textContent=t,prP=(a,o)=>post('/api/predict',{action:a,...(o||{})}),prN=x=>x==null?'':Math.abs(x)>=1000?Math.round(x).toLocaleString():Math.abs(x)>=100?x.toFixed(1):x.toFixed(3);
function prSave(f){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([f.text],{type:'text/csv'}));a.download=f.name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),4000)}
async function prList(keep){const r=await prP('list');const o=r.tables.map(t=>`<option>${esc(t)}</option>`).join('');const t=$('#pr_t').value,n=$('#pr_n').value;$('#pr_t').innerHTML=o||'<option value="">add a table first</option>';$('#pr_n').innerHTML='<option value="">rows without an answer</option>'+o;if(keep||t)$('#pr_t').value=keep||t;if(n)$('#pr_n').value=n;
 $('#pr_l').innerHTML=r.runs.length?r.runs.map(x=>`<div style="margin:4px 0"><button data-r="${esc(x.name)}">Open</button> <b>${esc(x.name)}</b> <span class="mut">${esc(x.when)} · ${x.rows.toLocaleString()} rows · ${esc(x.kind)} · ${Math.round(100*x.better)}% less error than guessing</span></div>`).join(''):'<span class="mut">none yet</span>';
 $('#pr_l').querySelectorAll('button').forEach(b=>b.onclick=()=>prShow(b.dataset.r));if(r.tables.length&&$('#pr_t').value)await prCols();if(r.job.state==='running')prWait()}
async function prCols(y){y=y||$('#pr_y').value;const r=await prP('columns',{table:$('#pr_t').value});if(r.error)return prS(r.error);PRC=r.columns;const can=PRC.filter(c=>c.could_be);const last=can.filter(c=>c.missing>0).concat(can.slice().reverse());$('#pr_y').innerHTML=can.map(c=>`<option value="${esc(c.name)}">${esc(c.name)} (${esc(c.could_be)})</option>`).join('');if(can.some(c=>c.name===y))$('#pr_y').value=y;else if(last[0])$('#pr_y').value=last[0].name;
 const none='<option value="">no</option>';$('#pr_g').innerHTML=none+PRC.map(c=>`<option>${esc(c.name)}</option>`).join('');$('#pr_o').innerHTML=none+PRC.filter(c=>['date','number','id'].includes(c.type)).map(c=>`<option>${esc(c.name)}</option>`).join('');
 $('#pr_c').innerHTML=PRC.map(c=>`<label class="chk"><input type="checkbox" value="${esc(c.name)}" ${['id','constant'].includes(c.type)?'':'checked'}> ${esc(c.name)} <span class="mut">${c.type}${c.missing?`, ${Math.round(100*c.missing/r.rows)}% empty`:''}</span></label>`).join('');prS(`${r.rows.toLocaleString()} rows, ${PRC.length} columns`)}
async function prWait(){const j=await prP('status');if(j.state==='running'){prS(j.message+' · '+Math.round((Date.now()/1000-j.started)/6)/10+' min');$('#pr_go').disabled=true;return setTimeout(prWait,1500)}$('#pr_go').disabled=false;if(j.state==='failed')return prS('Not finished: '+j.message);if(j.state==='done'){prS(j.message);await prList();prS(j.message);prShow(j.name)}}
async function prShow(name){const r=await prP('result',{name});if(r.error)return prS(r.error);const M=r.methods,mix=M[M.length-1],keys=Object.keys(mix).filter(k=>!['method','seconds','share','loss','better_than_nothing','range'].includes(k)),pc=x=>Math.round(100*x)+'%';const tabs=(await prP('list')).tables;
 const sure=mix.range[0]>0;$('#pr_out').innerHTML=`<h3>${esc(name)}</h3><p>${sure?`The mix makes <b>${pc(mix.better_than_nothing)} less error</b> than guessing without the columns (likely ${pc(mix.range[0])} to ${pc(mix.range[1])}).`:`<b>No reliable prediction found.</b> The columns do not clearly say more than guessing.`} Tested on ${r.rows.toLocaleString()} rows in ${r.folds} parts, ${esc(r.tested_on)}.</p>`
 +r.warnings.map(w=>`<div class="w"><b>${esc(w.what)}</b> ${esc(w.text)}</div>`).join('')+(r.not_in_test.length?`<div class="w"><b>left out</b> not in the file to predict: ${r.not_in_test.map(esc).join(', ')}</div>`:'')
 +`<table><tr><th>Method</th>${keys.map(k=>`<th class="n">${esc(k)}</th>`).join('')}<th class="n">less error than guessing</th><th class="n">part of the mix</th><th class="n">seconds</th></tr>${M.map(m=>`<tr${m===mix?' style="font-weight:600"':''}><td>${esc(m.method)}</td>${keys.map(k=>`<td class="n">${prN(m[k])}</td>`).join('')}<td class="n">${pc(m.better_than_nothing)}</td><td class="n">${m.share==null?'':pc(m.share)}</td><td class="n">${m.seconds||''}</td></tr>`).join('')}</table>`
 +(r.honest?`<details style="margin-top:8px"><summary>When it says 70%, does it happen in 70%?</summary><table><tr><th class="n">said</th><th class="n">happened</th><th class="n">rows</th></tr>${r.honest.map(h=>`<tr><td class="n">${pc(h.said)}</td><td class="n">${pc(h.happened)}</td><td class="n">${h.rows}</td></tr>`).join('')}</table></details>`:'')
 +`<h3>What matters</h3><table>${r.important.filter(i=>i.share>.003).map(i=>`<tr><td>${esc(i.column)}</td><td style="width:260px"><div class="bar" style="width:${Math.max(1,100*i.share)}%"></div></td><td class="n">${pc(i.share)}</td></tr>`).join('')}</table>`
 +(r.depends.length?`<h3>Effects that depend on something else</h3><table><tr><th>When this grows</th><th>effect in one group</th><th>effect in the other</th></tr>${r.depends.map(d=>`<tr><td>${esc(d.column)}${d.from===0&&d.to===1?'':` <span class="mut">${d.from} → ${d.to}</span>`}</td><td>${esc(d.low)} <span class="mut">${esc(d.low_is)}</span></td><td>${esc(d.high)} <span class="mut">${esc(d.high_is)}</span></td></tr>`).join('')}</table><p class="mut">What the model uses, not proof of cause.</p>`:'')
 +`<div class="row" style="margin-top:10px">${r.to_predict?`<button id="pr_dl">Save ${r.to_predict.toLocaleString()} predictions (CSV)</button><label>In the form of a competition's sample file <select id="pr_sa">${tabs.map(t=>`<option${/sample|submission/i.test(t)?' selected':''}>${esc(t)}</option>`).join('')}</select></label><button id="pr_sg">Save for the competition</button>`:''}<label>Use the trained model on <select id="pr_nt">${tabs.map(t=>`<option>${esc(t)}</option>`).join('')}</select></label><button id="pr_ng">Predict these</button></div>`;
 if($('#pr_dl'))$('#pr_dl').onclick=async()=>{const f=await prP('predictions',{name});f.error?prS(f.error):prSave(f)};if($('#pr_sg'))$('#pr_sg').onclick=async()=>{const f=await prP('submission',{name,sample:$('#pr_sa').value});f.error?prS(f.error):(prSave(f),prS('saved: '+f.name))};$('#pr_ng').onclick=async()=>{prS('predicting…');const f=await prP('new',{name,table:$('#pr_nt').value});if(f.error)return prS(f.error);prSave(f);prS('saved: '+f.name)}}
const MKN={y3m:'3-month yield',y2:'2-year yield',y5:'5-year yield',y10:'10-year yield',y30:'30-year yield',dollar:'Dollar (broad)',eur:'Euro',gbp:'Pound',jpy:'Yen',cny:'Yuan',wti:'Oil (WTI)',brent:'Oil (Brent)',gas:'Natural gas'};
async function mkGo(){const o=$('#mk_o'),n=x=>x.trim()===''?null:Number(x.replace(',','.').replace(/[^\d.+-]/g,''));o.textContent='looking at the past…';const k=$('#mk_k').value;const r=await post('/api/market',{action:'verdict',kind:k,value:n($('#mk_v').value),previous:n($('#mk_p').value),target:k==='fed'?n($('#mk_g').value):null,day:$('#mk_d').value});
 if(r.error||!r.sizes)return o.textContent=/unable to open|no such/i.test(r.error||'')?'Collect "Markets and announcements" in the Data tab first.':(r.error||'no answer');const V=Object.fromEntries(r.markets.map(m=>[m.series,m]));
 o.innerHTML=`<table><tr><th>Market</th><th class="n">in 8 of 10 cases the move stays under</th><th class="n">against a usual day</th>${r.markets.length?'<th>direction after similar news</th><th>nearest cases (day: move)</th>':''}</tr>${r.sizes.map(z=>{const v=V[z.series],far=v&&v.share_up!=null&&Math.abs(v.share_up-.5)*2*Math.sqrt(v.n)>=3;return `<tr><td>${esc(MKN[z.series]||z.series)}</td><td class="n">±${z.under}${r.unit[z.series]==='bp'?' bp':'%'}</td><td class="n">×${z.against_usual}</td>${r.markets.length?`<td>${v&&v.share_up!=null?`${far?esc(v.say):'no reliable direction'} <span class="mut">(up ${Math.round(100*v.share_up)}% of ${v.n})</span>`:esc(v?v.say:'')}</td><td class="mut">${v&&v.nearest?v.nearest.slice(0,3).map(c=>`${c.day}: ${c.move>0?'+':''}${c.move}`).join(' · '):''}</td>`:''}</tr>`}).join('')}</table><p class="mut">bp = 0.01 percentage points. Prices known up to ${esc(r.sizes[0]?r.sizes[0].last_price_day:'')}. "Up" for the euro and the pound means dollars per unit; for the yen and yuan, units per dollar.</p>`}
document.addEventListener('DOMContentLoaded',()=>{const D=new Date();D.setMinutes(D.getMinutes()-D.getTimezoneOffset());$('#mk_d').value=D.toISOString().slice(0,10);$('#mk_go').onclick=mkGo;$('#mk_k').onchange=()=>{$('#mk_tl').hidden=$('#mk_k').value!=='fed'}});
document.addEventListener('DOMContentLoaded',()=>{document.querySelector('nav button[data-t="predict"]').addEventListener('click',()=>prList());$('#pr_t').onchange=()=>prCols();$('#pr_n').onchange=async()=>{if(!$('#pr_n').value)return;const r=await prP('columns',{table:$('#pr_n').value});if(r.error)return prS(r.error);const h=new Set(r.columns.map(c=>c.name)),m=PRC.filter(c=>!h.has(c.name)&&c.could_be);if(m.length)$('#pr_y').value=m[m.length-1].name};
 $('#pr_f').onchange=async e=>{let first='';for(const f of e.target.files){prS('reading '+f.name+'…');const b64=await new Promise((ok,no)=>{const r=new FileReader();r.onload=()=>ok(r.result.split(',')[1]);r.onerror=no;r.readAsDataURL(f)});const r=await prP('upload',{name:f.name,data_b64:b64});if(r.error)return prS(f.name+': '+r.error);first=first||f.name}e.target.value='';await prList(first)};
 $('#pr_go').onclick=async()=>{const y=$('#pr_y').value;const leave=[...$('#pr_c').querySelectorAll('input:not(:checked)')].map(x=>x.value).filter(x=>x!==y);const r=await prP('start',{train:$('#pr_t').value,target:y,test:$('#pr_n').value,leave,group:$('#pr_g').value,order:$('#pr_o').value,minutes:$('#pr_m').value});if(r.error)return prS(r.error);$('#pr_out').innerHTML='';prWait()}});
$('#lib_fetch').onclick=()=>libAdd({wiki:$('#lib_wiki').value.trim()});$('#lib_add').onclick=()=>libAdd({title:$('#lib_title').value.trim(),text:$('#lib_text').value.trim()});$('#pj_create').onclick=pjCreate;
document.querySelector('nav button[data-t=library]').addEventListener('click',()=>{libList();learnedList();pjList();modList()});
document.querySelector('nav button[data-t=system]').addEventListener('click',()=>{bkList();ptShow()});
async function ask(){const q=$('#q').value.trim();if(!q)return;$('#q').value='';add('you',esc(q));const w=add('','<span class="mut">looking…</span>');let r;
 try{r=await post('/api/ask',{question:q,opts:{live:$('#o_live').checked}})}catch(e){r={error:'gramlab does not answer. Is its window still open?'}}
 if(r.error){w.innerHTML=`<span class="dir-reversed">${esc(r.error)}</span>`;return}
 const online=/read online/.test(r.why),src=r.title?(online?`<a href="https://en.wikipedia.org/wiki/${encodeURIComponent(r.title.replace(/ /g,'_'))}" target="_blank" rel="noopener" style="color:var(--acc)">${esc(r.title)}</a>`:esc(r.title)):'';
 w.innerHTML=`${esc(r.text)}${src?`<div class="mut" style="font-size:12px;margin-top:8px">Source: ${src} · ${r.seconds} s</div>`:''}`+(r.title?`<div class="fb"><button class="ghost" data-k="up" title="right">👍</button> <button class="ghost" data-k="down" title="wrong">👎</button> <details style="display:inline-block;vertical-align:top;margin-left:6px"><summary>correct it</summary><div class="ask"><input type="text" class="fbt" placeholder="the right article's title"><button data-k="pick">Use this one</button></div><div class="ask"><input type="text" class="fbf" placeholder="the right fact, as one sentence"><input type="text" class="fbs" placeholder="address of its source"><button data-k="fact">Remember</button></div></details> <span class="fbr mut"></span></div>`:'');$('#log').scrollTop=1e9;
 w.querySelectorAll('.fb button').forEach(b=>b.onclick=async()=>{const k=b.dataset.k,out=w.querySelector('.fbr'),body={kind:k,question:q,title:r.title,why:r.why};if(k==='pick'&&!(body.title=w.querySelector('.fbt').value.trim()))return;if(k==='fact'){body.text=w.querySelector('.fbf').value.trim();body.source=w.querySelector('.fbs').value.trim();if(!body.text)return}
  out.textContent='…';let a=await post('/api/feedback',body);if(k==='fact'&&a.ok===false&&(a.reasons||[]).some(x=>x.includes('confirm'))&&confirm('No article says this. Save it as your own statement?')){body.confirm=true;a=await post('/api/feedback',body)}
  out.textContent=a.error||(k==='fact'?(a.ok?'remembered':'not accepted: '+(a.reasons||[]).join('; ')):k==='pick'?`this question will use “${body.title}”`:k==='down'?'noted, thank you':'noted')})}
$('#send').onclick=ask;$('#q').onkeydown=e=>{if(e.key==='Enter')ask()};
const GN={right:'right',right_article:'right article, wrong sentence',wrong_article:'wrong article (answer is in the index)',no_data:'answer not found in the index',crash:'crash'};
async function board(){const b=await post('/api/board',{});if(b.error)return $('#wb_o').textContent=b.error;const T=b.tasks,n=(k,s)=>(T[k]||{})[s]||0,open=k=>n(k,'open')+n(k,'taken');
 const rows=[['Collector','read a whole article',open('read'),n('read','done')],['Collector','find an article for a question',open('find'),n('find','done')],['Examiner','ask again after an article came',open('ask again'),n('ask again','done')]];const g=b.asked_again,all=g['right now']+g['still wrong'];
 $('#wb_o').innerHTML=`<table><tr><th>Tool</th><th>Work</th><th>waiting</th><th>done</th></tr>${rows.map(r=>`<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2].toLocaleString()}</td><td>${r[3].toLocaleString()}</td></tr>`).join('')}</table>`+(all?`<p>Asked again after an article came: <b>${g['right now']} of ${all}</b> are right now.</p>`:'')
 +(()=>{const g=b.gate||{},i=g.info||{};return `<p>Deep library from Kaggle: <b>${esc(g.state)}</b>${i.articles?` · ${i.articles.toLocaleString()} articles, ${i.passages.toLocaleString()} passages`:''}${g.result?`<br>${esc(g.result)}`:''}${g.looked?` <span class="mut">looked ${esc(g.looked)}</span>`:''} <button id="wb_k">Look now</button></p>`})()
 +(b.next.length?`<details><summary>Next</summary>${b.next.map(x=>`<div>${esc(x.kind==='read'?'read':'find')}: ${esc(x.subject)}${x.questions>1?` <span class="mut">${x.questions} questions</span>`:''}</div>`).join('')}</details>`:'')+(b.last.length?`<details><summary>Last done</summary>${b.last.map(x=>`<div><span class="mut">${esc(x.when)}</span> ${esc(x.subject)}: ${esc(x.result||'')}</div>`).join('')}</details>`:'');$('#wb_k').onclick=async()=>{await post('/api/board',{action:'look'});$('#wb_k').textContent='looking…'}}
async function gym(act){board();const s=await post('/api/gym',{action:act||'status'});if(s.error&&!s.total){$('#gy_t').textContent=s.error;return}
 $('#gy_t').textContent=`${s.on?(s.phase==='measure'?`measuring ${s.measured}/${s.holdout_size}`:s.phase==='export'?`preparing training data ${s.export.cursor.toLocaleString()}/10,400`:'running'):'stopped'} · question ${s.cursor.toLocaleString()} of ${s.total.toLocaleString()} · ${s.sec_per_question}s each · ${s.pairs.toLocaleString()} training pairs saved`+(s.error?' · '+s.error:'');
 let h='';if(s.scores.length)h+='<h3>Held-out score per version</h3><table><tr><th>when</th><th>version</th><th>right</th><th>confidently wrong</th><th>conversation</th><th>by topic</th></tr>'+s.scores.slice().reverse().map(x=>`<tr><td>${esc(x.when)}</td><td>${esc(x.rev)}${x.mode==='online'?' · online':x.mode==='science'?' · science (100)':''}</td><td>${(100*x.right).toFixed(1)}%</td><td>${(100*x.confidently_wrong).toFixed(1)}%</td><td>${(100*x.dialogue).toFixed(0)}%</td><td>${esc(Object.entries(x.topics).map(([k,v])=>k+' '+(100*v).toFixed(0)+'%').join(', '))}</td></tr>`).join('')+'</table>';
 h+=`<h3>This version so far: ${s.asked.toLocaleString()} questions</h3><table>`+Object.keys(GN).filter(k=>s.grades[k]).map(k=>`<tr><td>${GN[k]}</td><td>${s.grades[k]}</td><td>${(100*s.share[k]).toFixed(1)}%</td></tr>`).join('')+'</table>';
 for(const k in s.examples)if(s.examples[k].length)h+=`<details><summary>${GN[k]||esc(k)} — latest examples</summary>`+s.examples[k].map(e=>`<div style="margin:6px 0"><b>${esc(e.question)}</b> <span class="mut">expected ${esc((e.answer||[]).join(' / '))}</span><br>read “${esc(e.title)}”${e.good_title?`, should be “${esc(e.good_title)}”`:''}${e.note?' · '+esc(e.note):''}</div>`).join('')+'</details>';
 $('#gy_out').innerHTML=h}
$('#gy_go').onclick=()=>gym('start');$('#gy_stop').onclick=()=>gym('stop');$('#gy_ref').onclick=()=>gym();document.querySelector('nav button[data-t=system]').addEventListener('click',()=>gym());
$('#gy_add').onclick=async()=>{const items=$('#gy_txt').value.split('\n').map(l=>l.split('|')).filter(x=>x.length>1).map(x=>({question:x[0].trim(),answer:x.slice(1).map(y=>y.trim())}));const r=await post('/api/gym',{action:'import',items});$('#gy_at').textContent=r.error||`${r.added} added`;if(r.added)$('#gy_txt').value='';};
let DS=[],DSN='',DSW=0;
const dsize=b=>b>1048576?(b/1048576).toFixed(0)+' MB':Math.ceil(b/1024)+' KB';
async function dsList(r){r=r&&r.datasets?r:await post('/api/datasets');if(!r.datasets){$('#ds_t').textContent=r.error||'';return}DS=r.datasets;$('#ds_t').textContent='saved in '+r.folder;
 $('#ds_cards').innerHTML=DS.map(d=>{const j=d.job,busy=j&&(j.state==='running'||j.state==='waiting');const n=(d.tables||[]).reduce((a,t)=>a+(t.rows||0),0);
  return `<div class="card"><h3>${esc(d.title)} <span class="pill">${esc(d.topic||'')}</span></h3>${esc(d.about)}<div class="mut" style="font-size:12px;margin-top:6px">${d.ready?`${n.toLocaleString()} rows · ${dsize(d.bytes)} · collected ${esc((d.collected||'').slice(0,10))}<br>`:'not collected yet<br>'}${esc(d.source)} · ${esc(d.licence)}</div>${j&&j.state!=='done'?`<div class="${j.state==='failed'?'dir-reversed':'mut'}" style="margin-top:4px">${esc(j.message)}</div>`:''}<div style="margin-top:8px">${d.ready?`<button data-o="${esc(d.name)}">Open</button> `:''}${d.can_update&&!busy?`<button data-u="${esc(d.name)}">${d.ready?'Update':'Collect'}</button>`:''}</div></div>`}).join('');
 $('#ds_cards').querySelectorAll('[data-o]').forEach(b=>b.onclick=()=>dsOpen(b.dataset.o));
 $('#ds_cards').querySelectorAll('[data-u]').forEach(b=>b.onclick=async()=>dsList(await post('/api/datasets',{action:'collect',name:b.dataset.u})));
 clearTimeout(DSW);if(DS.some(d=>d.job&&(d.job.state==='running'||d.job.state==='waiting')))DSW=setTimeout(dsList,3000)}
function dsOpen(n){const d=DS.find(x=>x.name===n);if(!d)return;DSN=n;$('#ds_room').style.display='';$('#ds_name').textContent=d.title;
 $('#ds_info').innerHTML=`${esc(d.version||'')}${d.notes?' · '+esc(d.notes):''} · <a href="${esc(d.source_url)}" target="_blank" rel="noopener" style="color:var(--acc)">source</a> · <a href="${esc(d.licence_url)}" target="_blank" rel="noopener" style="color:var(--acc)">licence</a>`+((d.checks||[]).length?`<details><summary>${d.checks.length} checks passed</summary>${d.checks.map(c=>`<div>✓ ${esc(c.check)}${c.detail?` <small>${esc(c.detail)}</small>`:''}</div>`).join('')}</details>`:'');
 $('#ds_tables').innerHTML=(d.tables||[]).map(t=>`<div style="margin:4px 0"><button data-tb="${esc(t.name)}">${esc(t.name)}</button> <span class="mut">${t.rows!=null?t.rows.toLocaleString()+' rows · ':'ready-made view · '}${esc(t.columns.join(', '))}${(d.table_notes||{})[t.name]?'<br><small>'+esc(d.table_notes[t.name])+'</small>':''}</span></div>`).join('');
 $('#ds_tables').querySelectorAll('button').forEach(b=>b.onclick=()=>{$('#ds_sql').value=`SELECT * FROM ${b.dataset.tb} LIMIT 100`;dsRun()});
 $('#ds_ex').innerHTML=(d.examples||[]).length?'try: '+d.examples.map((e,i)=>`<button data-e="${i}">${esc(e.title)}</button>`).join(' '):'';
 $('#ds_ex').querySelectorAll('button').forEach(b=>b.onclick=()=>{$('#ds_sql').value=d.examples[+b.dataset.e].sql;dsRun()});
 $('#ds_sql').value='';$('#ds_out').innerHTML='';$('#ds_chart').innerHTML='';$('#ds_qt').textContent='';$('#ds_name').scrollIntoView({behavior:'smooth'})}
async function dsRun(){$('#ds_qt').textContent='…';const r=await post('/api/datasets',{action:'query',name:DSN,sql:$('#ds_sql').value});$('#ds_chart').innerHTML='';$('#ds_out').innerHTML='';
 if(r.error){$('#ds_qt').textContent=r.error;return}$('#ds_qt').textContent=`${r.rows.length.toLocaleString()} rows${r.more?' shown, there are more (Download CSV gets all)':''} · ${r.seconds}s`;
 $('#ds_chart').innerHTML=dsChart(r);
 $('#ds_out').innerHTML=`<table><tr>${r.columns.map(c=>`<th>${esc(c)}</th>`).join('')}</tr>${r.rows.slice(0,500).map(x=>`<tr>${x.map(v=>`<td>${v==null?'<span class="mut">–</span>':esc(typeof v==='number'&&Math.abs(v)>=10000?v.toLocaleString():v)}</td>`).join('')}</tr>`).join('')}</table>`}
function dsChart(r){const R=r.rows;if(R.length<2||r.columns.length!==2||!R.every(x=>x[0]!=null&&(x[1]==null||typeof x[1]==='number')))return '';
 const P=R.filter(x=>x[1]!=null),v=P.map(x=>x[1]);if(P.length<2)return '';const f=n=>Math.abs(n)>=1e4?Number(n.toPrecision(3)).toLocaleString():String(+n.toFixed(2));
 const isT=P.every(x=>/^\d{4}(-\d\d(-\d\d)?)?$/.test(String(x[0])))&&P.every((x,i)=>!i||String(x[0])>=String(P[i-1][0]));
 if(isT){const W=760,H=240,L=70,B=24,T=12,t=x=>{const a=String(x).split('-');return +a[0]+((+a[1]||1)-1)/12+((+a[2]||1)-1)/372},t0=t(P[0][0]),t1=t(P[P.length-1][0]);let lo=Math.min(...v),hi=Math.max(...v);if(lo>0&&lo<hi*0.5)lo=0;if(hi===lo)hi=lo+1;
  const X=x=>L+(W-L-14)*(t(x)-t0)/((t1-t0)||1),Y=y=>T+(H-T-B)*(1-(y-lo)/(hi-lo));let g='';for(let i=0;i<=4;i++){const y=lo+(hi-lo)*i/4;g+=`<line x1="${L}" x2="${W-14}" y1="${Y(y)}" y2="${Y(y)}" stroke="var(--line)"/><text x="${L-8}" y="${Y(y)+4}" text-anchor="end" fill="var(--mut)" font-size="11">${f(y)}</text>`}
  const step=Math.max(1,Math.ceil(P.length/7));P.forEach((p,i)=>{if(i%step===0)g+=`<text x="${X(p[0])}" y="${H-6}" text-anchor="middle" fill="var(--mut)" font-size="11">${esc(String(p[0]).slice(0,7))}</text>`});
  return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:860px;margin-top:10px" role="img" aria-label="${esc(r.columns[1])} over time">${g}<path fill="none" stroke="var(--acc)" stroke-width="2" d="${P.map((p,i)=>(i?'L':'M')+X(p[0]).toFixed(1)+' '+Y(p[1]).toFixed(1)).join('')}"/>${P.length<=400?P.map(p=>`<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="${P.length>60?4:3}" fill="${P.length>60?'transparent':'var(--acc)'}"><title>${esc(p[0])}: ${f(p[1])}</title></circle>`).join(''):''}</svg>`}
 if(P.length>40||v.some(x=>x<0))return '';const m=Math.max(...v)||1;
 return `<div style="max-width:860px;margin-top:10px">${P.map(p=>`<div style="display:flex;align-items:center;gap:8px;margin:3px 0;font-size:12px"><span style="width:240px;text-align:right;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(p[0])}">${esc(p[0])}</span><span style="flex:1"><span style="display:block;height:12px;border-radius:0 3px 3px 0;background:var(--acc);width:${Math.max(0.3,100*p[1]/m)}%"></span></span><span style="width:80px" class="mut">${f(p[1])}</span></div>`).join('')}</div>`}
$('#ds_run').onclick=dsRun;$('#ds_sql').onkeydown=e=>{if(e.key==='Enter'&&(e.ctrlKey||e.metaKey))dsRun()};
$('#ds_csv').onclick=async()=>{if(!$('#ds_sql').value.trim())return;$('#ds_qt').textContent='preparing…';const r=await post('/api/datasets',{action:'csv',name:DSN,sql:$('#ds_sql').value.replace(/\s+LIMIT 100\s*$/,'')});if(r.error){$('#ds_qt').textContent=r.error;return}
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeff'+r.csv],{type:'text/csv'}));a.download=DSN+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);$('#ds_qt').textContent=`${r.rows.toLocaleString()} rows saved${r.more?' (cut at one million)':''}`};
$('#ds_all').onclick=async()=>dsList(await post('/api/datasets',{action:'collect'}));
document.querySelector('nav button[data-t=data]').addEventListener('click',()=>dsList());
let RLW=0,RLC=[],RLR=null;const rl=(a,o)=>post('/api/relate',{action:a,table:$('#rl_t').value||'health-survey',outcome:$('#rl_y').value,...o});
const RLN={holds:'holds',curve:'too little and too much','turns around':'opposite of first impression',redirected:'may belong to something later',explained:'explained by others','explained by age and sex':'explained by age and sex','runs the other way':'result of the outcome','needs the assumption':'only with the assumption','not confirmed':'idea only','no link':'no link','too little data':'too little data'};
async function rlInit(){const r=await post('/api/relate');if(r.error){$('#rl_s').textContent=r.error;return}const t=$('#rl_t'),old=t.value;t.innerHTML=(r.tables||[]).map(x=>`<option value="${esc(x)}">${x==='health-survey'?'US health survey':esc(x)}</option>`).join('');if(old&&r.tables.includes(old))t.value=old;
 if(!r.tables.length){$('#rl_s').textContent='First collect "US health survey" in the Data tab, or choose your own table.';return}rlIdeas(r.ideas);rlJob(r.job);await rlCols()}
async function rlCols(){$('#rl_all').style.display=$('#rl_t').value==='health-survey'?'':'none';const r=await rl('columns');if(r.error){$('#rl_s').textContent=r.error;return}RLC=r.columns;$('#rl_co').innerHTML='';const y=$('#rl_y').value,o=RLC.map(c=>`<option value="${esc(c.name)}">${esc(c.words)}</option>`).join('');$('#rl_y').innerHTML=o;$('#rl_x').innerHTML=o;$('#rl_y').value=RLC.some(c=>c.name===y)?y:RLC.some(c=>c.name==='systolic')?'systolic':RLC[RLC.length-1].name;
 $('#rl_pt').innerHTML='<table><tr><th>Column</th><th>Filled</th><th>Place in the order</th></tr>'+[...new Map(RLC.map(c=>[c.of,c])).values()].map(c=>`<tr><td>${esc(c.of===c.name?c.words:c.of)}</td><td>${c.filled}%</td><td><select data-of="${esc(c.of)}"><option value="">order unknown</option>${r.places.map((p,i)=>`<option value="${i}" ${c.place===i?'selected':''}>${p}</option>`).join('')}</select></td></tr>`).join('')+'</table>'+((r.notes||[]).length?`<p class="mut">${r.notes.map(esc).join('<br>')}</p>`:'');
 $('#rl_pt').querySelectorAll('select').forEach(s=>s.onchange=async()=>{const p={};$('#rl_pt').querySelectorAll('select').forEach(q=>p[q.dataset.of]=q.value===''?null:+q.value);await rl('places',{places:p});$('#rl_s').textContent='Order saved. Search again to use it.'});rlShow()}
async function rlShow(){const y=$('#rl_y').value,c=RLC.find(c=>c.name===y);$('#rl_yw').textContent=c?c.words:'';const r=await rl('result');RLR=r.none?null:r;if(r.none){$('#rl_out').innerHTML='<p class="mut">Not searched yet.</p>';$('#rl_cf').innerHTML='';return}
 const n=v=>v==null?'':(+v).toLocaleString(undefined,{maximumFractionDigits:2}),sg=v=>v==null?'':(v>0?'+':'')+n(v);
 $('#rl_out').innerHTML=`<p><b>${esc(r.words)}</b>: ${r.people.toLocaleString()} people, ${r.tested} questions, ${esc(r.how)}. Changes are in ${esc(r.unit)}.</p>${r.assumption?`<p class="mut">${esc(r.assumption)}</p>`:''}<table><tr><th>Factor</th><th>Verdict</th><th>At first</th><th>Same age and sex</th><th>Fair comparison</th><th>95% range</th><th>Evidence (0-10)</th>${r.assumption?'<th>As measured</th>':''}</tr>`+r.relations.map((x,i)=>`<tr data-i="${i}" style="cursor:pointer"><td>${esc(x.words||x.factor)}<br><small class="mut">${esc(x.per||'')}</small></td><td>${RLN[x.verdict]||x.verdict}</td><td>${sg(x.seen)}</td><td>${sg(x.after_age_sex)}</td><td>${x.verdict==='curve'?'turns at '+n(x.turns_at):sg(x.after_all)}</td><td>${x.range&&x.verdict!=='curve'?sg(x.range[0])+' to '+sg(x.range[1]):''}</td><td>${x.score==null?'':n(x.score)}</td>${r.assumption?`<td>${sg(x.as_measured)}</td>`:''}</tr><tr id="rl_d${i}" style="display:none"><td colspan="8">${rlWhy(x,r)}</td></tr>`).join('')+'</table><p class="mut">Click a row to see why.</p>';
 $('#rl_out').querySelectorAll('tr[data-i]').forEach(t=>t.onclick=()=>{const d=$('#rl_d'+t.dataset.i);d.style.display=d.style.display==='none'?'':'none'});
 const F=[...new Set(['age','female',...(r.treated_by?[r.treated_by]:[]),...r.relations.filter(x=>['holds','curve','turns around'].includes(x.verdict)).map(x=>x.factor)])].filter(k=>RLC.some(c=>c.name===k)).concat(y);$('#rl_cf').innerHTML=F.map(k=>{const c=RLC.find(c=>c.name===k);return `<label style="margin:4px 10px 4px 0">${esc(c.words)}<br>${c.yesno?`<select data-k="${esc(k)}"><option value=""></option><option value="1">yes</option><option value="0">no</option></select>`:`<input type="number" step="any" data-k="${esc(k)}" style="width:90px"> <small class="mut">${esc(c.unit)}</small>`}</label>`}).join('')}
function rlWhy(x,r){let h=esc((x.why||'').replace(/^./,c=>c.toUpperCase()));if(x.explained_by&&x.explained_by.length)h+='<br>Taken over by: '+x.explained_by.map(e=>`${esc(e[0])} (${Math.min(100,Math.round(e[1]*100))}%)`).join(', ');if(x.with_later!=null)h+=`<br>After comparing people with the same body and conditions too: ${x.with_later} ${esc(r.unit)}`;(x.groups||[]).forEach(g=>{const k=Object.keys(g).filter(k=>k!=='by'&&k!=='opposite');h+=`<br>Different by ${esc(g.by)}: ${k.map(a=>`${esc(a)} ${g[a]}`).join(', ')}${g.opposite?' (opposite directions)':''}`});
 if(x.without_treated)h+=`<br>Among people not ${esc(x.without_treated.treatment)}: ${x.without_treated.effect}${x.without_treated.clear?'':' (not clear)'}`;if(x.score!=null)h+=`<br>A hidden factor would have to explain ${x.hidden_factor_needs}% of what is left in both to erase it. ${x.known?'Already described: '+esc(x.known)+'.':'Not in the list of known relations.'}<br><small class="mut">Score: ${Object.entries(x.score_parts).map(([a,b])=>esc(a)+' '+b).join(', ')}</small>`;if(x.told_by)h+=`<br><small class="mut">Told by: ${esc(x.told_by)}. Place: ${esc(x.place)}. People: ${(x.people||0).toLocaleString()}. Corrected for: ${(x.corrected_for||[]).map(esc).join(', ')||'nothing'}</small>`;return h}
function rlJob(j){clearTimeout(RLW);if(!j)return;$('#rl_s').textContent=j.state==='idle'?'':j.state==='running'?'Searching: '+j.message:j.state==='failed'?'Failed: '+j.message:j.message;if(j.state==='running')RLW=setTimeout(async()=>{const r=await post('/api/relate');rlJob(r.job);if(r.job.state!=='running')rlShow()},2000)}
function rlIdeas(L){$('#rl_il').innerHTML=(L||[]).slice().reverse().map(i=>`<div style="margin:6px 0"><b>${esc(i.answer)}</b>: ${esc(i.x)} goes with ${i.way==='any'?'a different':i.way} ${esc(i.y)} <small class="mut">${esc(i.when)}</small><br><small>${esc(i.relation.why||'')} ${i.relation.after_all!=null?`Fair comparison: ${i.relation.after_all} ${esc(i.unit)} ${esc(i.relation.per)}.`:''}</small></div>`).join('')||'<span class="mut">No hypotheses yet.</span>'}
$('#rl_t').onchange=rlCols;$('#rl_y').onchange=rlShow;$('#rl_go').onclick=async()=>{const r=await rl('scan');r.error?$('#rl_s').textContent=r.error:rlJob(r)};$('#rl_all').onclick=async()=>{const r=await rl('scan',{outcome:''});r.error?$('#rl_s').textContent=r.error:rlJob(r)};
$('#rl_i').onclick=async()=>{$('#rl_i').disabled=true;const r=await rl('idea',{factor:$('#rl_x').value,way:$('#rl_w').value});$('#rl_i').disabled=false;if(r.error){$('#rl_s').textContent=r.error;return}rlIdeas((await post('/api/relate')).ideas)};
$('#rl_c').onclick=async()=>{const v={};$('#rl_cf').querySelectorAll('[data-k]').forEach(e=>{if(e.value!=='')v[e.dataset.k]=+e.value});const r=await rl('case',{values:v,medicines:$('#rl_m').value});if(r.error){$('#rl_co').textContent=r.error;return}const u=esc(r.unit||'');
 $('#rl_co').innerHTML=`<p>${r.similar_people.toLocaleString()} similar people${r.similar_by.length?' (same '+r.similar_by.map(esc).join(', ')+')':''} usually have <b>${r.usual_value} ${u}</b>. With these factors about <b>${r.expected_here} ${u}</b> is expected; people differ from that by about ±${r.spread}.${r.on_treatment?' Both numbers are for someone '+esc(r.on_treatment)+'.':''}${r.seen!=null?` Measured: <b>${r.seen}</b>, so ${r.unexplained} ${u} stays unexplained${Math.abs(r.unexplained_in_spreads)<2?', which is within ordinary differences':', which is unusual: look for something not in this table'}.`:''}</p>`+(r.factors.length?`<table><tr><th>Factor</th><th>Here</th><th>Usual</th><th>Shift</th><th>Applies?</th></tr>${r.factors.map(f=>`<tr><td>${esc(f.words)}</td><td>${f.value} ${esc(f.unit)}</td><td>${f.usual}</td><td>${f.shift>0?'+':''}${f.shift}</td><td>${f.applies?'yes':'no: '+esc(f.note)}</td></tr>`).join('')}</table>`:'')+((r.medicines||[]).length?'<p><b>Medicines</b><br>'+r.medicines.map(m=>!m.found?`${esc(m.medicine)}: not in the medicine tables`:m.effects.length?m.effects.map(e=>`${esc(m.medicine)}: the label names a possible change ${e.direction} <small class="mut">“${esc(e.sentence)}”</small>`).join('<br>'):`${esc(m.medicine)}: the label's side effects do not name this sign`).join('<br>')+'</p>':'')+(r.because.length?`<p class="mut">${r.because.map(esc).join(', ')}: a result of this outcome, so not counted as a reason.</p>`:'')+'<p class="mut">Statistics of groups, not a diagnosis of a person.</p>'};
$('#rl_f').onchange=async e=>{const f=e.target.files[0];if(!f)return;$('#rl_s').textContent='Reading '+f.name;const r=await rl('upload',{name:f.name,text:await f.text()});if(r.error){$('#rl_s').textContent=r.error;return}await rlInit();$('#rl_t').value=r.name;await rlCols();$('#rl_s').textContent=`${r.rows.toLocaleString()} rows, ${r.columns} usable columns. Check "Order of events", choose the outcome, then search.`;$('#rl_pl').open=true};
document.querySelector('nav button[data-t=relate]').addEventListener('click',rlInit);
status();
</script></body></html>"""


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8765); ap.add_argument("--writer", default=None); ap.add_argument("--no-browser", action="store_true"); ap.add_argument("--free-port", action="store_true", help="use the next free port when another gramlab already runs here")
    a = ap.parse_args(argv)
    # a crash (MemoryError while mounting shards, a hard fault in numpy) leaves its trace in gramlab-crash.log
    import faulthandler, traceback
    crash = open(Path(data_dir()) / "gramlab-crash.log", "a", buffering=1)
    faulthandler.enable(file=crash, all_threads=True)
    def _hook(t, v, tb, _old=sys.excepthook):
        crash.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n"); traceback.print_exception(t, v, tb, file=crash); _old(t, v, tb)
    sys.excepthook = _hook
    threading.excepthook = lambda args: _hook(args.exc_type, args.exc_value, args.exc_traceback)
    ensure_loaded(a.writer)
    from . import project as prj
    def _lead(title):
        chat = STATE.get("chat")
        if chat is None:
            return ""
        with STATE["ask_lock"]:
            p = chat.by_title(title) if chat._title.get(title.lower().strip()) is not None else None
            if p is None:
                import urllib.parse
                t2 = urllib.parse.unquote(title).replace("_", " ")
                p = chat.by_title(t2) if chat._title.get(t2.lower().strip()) is not None else None
            return (p or {}).get("text", "") or ""
    prj.Project.lead_lookup = _lead
    def _built():
        remount_modules()
        if STATE.get("gym"): STATE["gym"].ready = max(STATE["gym"].ready, prj.Project(data_dir(), "asked-for").state.get("built_when", 0))
    from . import workboard as wb
    board = STATE["board"] = wb.Board(data_dir()); asked = prj.Project(data_dir(), "asked-for")
    wb.repair(board, asked); wb.tidy(board, asked)                  # before the collector starts: both write the same files
    STATE["runner"] = prj.Runner(data_dir(), on_built=_built, busy=lambda: STATE["lock"].locked() or STATE["chat"] is None)
    STATE["runner"].start()                                   # projects switched on keep collecting while the app runs
    if not asked.state.get("board"):                          # first start with the board: its reading list, and what the examiner already knows
        asked.state.update(mode="list", board=True, enabled=True, delay=7, max_pages=50000); asked.save()
        def _fill():
            from .gym import read
            n = wb.fill_from_results(board, read(data_dir() / "user" / "gym" / "results.jsonl")); board.log("examiner", f"{n} tasks from earlier passes")
        threading.Thread(target=_fill, daemon=True).start()
    from .gym import Gym
    from .version import rev as _rev
    STATE["gym"] = Gym(data_dir(), lambda: STATE.get("chat"), STATE["ask_lock"], rev=_rev(), user_idle=lambda: not STATE.get("asking") and time.time() - STATE.get("last_user", 0) > 120, board=board)
    STATE["gym"].ready = asked.state.get("built_when", 0)
    from . import reading
    from . import rerank
    STATE["gym"].picker = rerank.label(getattr(STATE.get("chat"), "picker", None))
    STATE["gym"].reading = reading.label(getattr(STATE.get("chat"), "reading", None))          # what the chat really does, not what the file says
    STATE["gym"].start()                                      # resumes by itself after a restart if it was on
    from .gate import Gate
    def _reload():
        with STATE["lock"], STATE["ask_lock"]: STATE["chat"] = None; STATE["system"] = None
        import gc
        gc.collect(); ensure_loaded(None)
    STATE["gate"] = Gate(data_dir(), board, STATE["gym"], _reload); STATE["gate"].start()
    if a.free_port:
        import socket
        for port in range(a.port, a.port + 20):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) != 0:
                    a.port = port; break
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}"
    print(f"gramlab app -> {url}   (data: {data_dir()})", flush=True)
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
