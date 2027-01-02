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


def analyze_payload(text, only, upto):
    chat, system = ensure_loaded()
    if system is None:
        return {"error": "no models"}
    t = time.time()
    doc = system.run(text, "ui", upto=upto or None, only=only)
    an = doc.layers.get("analysis")
    out = {"seconds": round(time.time() - t, 2), "trace": doc.trace,
           "sentences": [s.text() for s in doc.layers.get("sentences", [])][:60] if "sentences" in doc.layers else None,
           "tags": [[(w, t_) for w, t_ in zip(s.forms, s.upos)] for s in doc.layers.get("sentences", [])][:8] if "sentences" in doc.layers else None,
           "entities": None, "records": None, "about": None, "skeleton": None, "direction": None, "prose": doc.layers.get("prose")}
    if an is not None:
        lab = an.reg.label
        out["entities"] = [{"id": e, "label": lab[e], "kind": an.reg.kind.get(e, "")} for e in list(lab)[:60]]
        out["records"] = [{"actor": lab[a], "action": v, "patient": lab[p], "status": st, "sentence": si} for a, v, p, st, si in an.records][:200]
    if "about" in doc.layers:
        out["about"] = [{"entity": a[0], "kind": a[1], "score": round(float(a[2]), 2)} for a in doc.layers["about"][:10]]
    if "skeleton" in doc.layers:
        out["skeleton"] = doc.layers["skeleton"]
    if "direction" in doc.layers:
        out["direction"] = doc.layers["direction"]
    return out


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
                chat, _ = ensure_loaded(body.get("writer_model") if body.get("writer") else None)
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
                                        "evidence": a.evidence, "direction": a.direction, "path": getattr(a, "path", {}), "actions": getattr(a, "actions", []), "parse": getattr(chat, "last_parse", {}), "trace": getattr(chat, "last_trace", []),
                                        "seconds": round(time.time() - t, 2)})
            if self.path == "/api/analyze":
                with STATE["ask_lock"]:
                    return self._send(200, analyze_payload(body.get("text", ""), body.get("components"), body.get("upto")))
            if self.path == "/api/debug":
                # routing internals for one question: parse, bio scores, by_name pool — for diagnosing a wrong article
                from .questions import understand, bio_score
                chat, _ = ensure_loaded(None)
                u = understand(body.get("question", ""))
                out = {"parse": {"type": u.type, "subject": u.subject, "patient": u.patient, "extra": u.extra}}
                if body.get("text"):
                    out["bio_score"] = bio_score(body["text"])
                if u.subject:
                    with STATE["ask_lock"]:
                        pool = chat.by_name(u.subject, limit=int(body.get("limit", 10)))
                    out["by_name"] = [{"title": p["title"], "bio": bio_score(p["text"]), "head": p["text"][:160]} for p in pool]
                    with STATE["ask_lock"]:
                        acr = chat.by_acronym(u.subject, all_hits=True) if len(u.subject.strip()) <= 6 else []
                        out["by_acronym"] = [str(p["title"]) for p in (acr or [])]
                        try:
                            out["search_top"] = [(round(float(sc), 2), str(chat.index.titles[j])) for sc, j in list(chat.bm25.search(u.subject.lower().strip(), k=15))]
                        except Exception as e:
                            out["search_top"] = repr(e)
                        probe = {}
                        for t in (out["by_acronym"][:3] + [str(p["title"]) for p in pool[:2]]):
                            try:
                                tm = chat.bm25.title_matches(t) if hasattr(chat.bm25, "title_matches") else []
                                probe[t] = {"title_matches": len(tm), "first_titles": [str(chat.index.titles[i]) for i in list(tm)[:3]], "article_passages": len(chat.article_passages(t, limit=50))}
                            except Exception as e:
                                probe[t] = {"error": repr(e)}
                        out["probe"] = probe
                if u.subject:
                    with STATE["ask_lock"]:
                        key = u.subject.lower().strip()
                        i = chat._title.get(key)
                        try:
                            out["title_map"] = {"key": key, "index": i, "title_at_index": (str(chat.index.titles[i]) if i is not None else None),
                                                "passage_title": (str(chat.index.passage(i).get("title")) if i is not None else None),
                                                "shards": [(n, off, len(ix)) for (n, ix, w), off in zip(chat.index.shards, chat.index.offsets)] if hasattr(chat.index, "shards") else "single",
                                                "by_title": (lambda p: p and str(p.get("title")))(chat.by_title(u.subject))}
                        except Exception as e:
                            out["title_map"] = {"error": repr(e)}
                if u.type == "compare":
                    with STATE["ask_lock"]:
                        out["pools"] = {side: [(str(p["title"]), how) for p, how in chat._sense_pool(side)] for side in (u.subject, u.patient)}
                        if (u.extra or {}).get("context"):
                            try:
                                dbg = []
                                hit, why = chat.by_context(u.subject, u.extra["context"], debug=dbg)
                                out["by_context"] = {"title": hit and str(hit["title"]), "why": why, "scored": dbg}
                            except Exception as e:
                                out["by_context"] = {"error": repr(e)}
                    out["exact_title"] = chat._title.get(u.subject.lower().strip())
                return self._send(200, out)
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
            if self.path == "/api/scan":
                from .scan import run as scan_run, fmt as scan_fmt, QUERIES, run_finance, fmt_finance
                chat, _ = ensure_loaded(None)
                if body.get("set") == "finance":
                    with STATE["ask_lock"]:
                        card = run_finance(chat, log_path=os.path.join(str(STATE.get("data_dir") or os.path.expanduser("~/gramlab-data")), "scan_log.jsonl"))
                    card["text"] = fmt_finance(card)
                    return self._send(200, card)
                with STATE["ask_lock"]:
                    card = scan_run(chat, queries=body.get("queries") or QUERIES, synth=not body.get("no_synth"),
                                    log_path=os.path.join(str(STATE.get("data_dir") or os.path.expanduser("~/gramlab-data")), "scan_log.jsonl"))
                card["text"] = scan_fmt(card)
                return self._send(200, card)
            if self.path == "/api/inspect":
                from .frames import inspect, FRAMES
                chat, _ = ensure_loaded(None)
                fr = body.get("frame", "asset")
                if fr not in FRAMES:
                    return self._send(400, {"error": f"unknown frame {fr}; one of {sorted(FRAMES)}"})
                with STATE["ask_lock"]:
                    d = inspect(chat, fr, body.get("subject", ""))
                return self._send(200, {"text": d.render(), "slots": {k: [list(x) for x in v] for k, v in d.slots.items()}, "missing": d.missing, "read": d.read})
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
                from .scan import _rev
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
            if self.path == "/api/summarize":
                # traceable extract: the most important sentences of the subject's article(s), question-aware
                from .summarizer import default_scorer, render as srender
                from .synth import Synthesizer
                chat, _ = ensure_loaded(None)
                q = (body.get("question") or "").strip(); subj = (body.get("subject") or "").strip()
                with STATE["ask_lock"]:
                    sc = getattr(chat, "summarizer", None) or default_scorer(getattr(chat, "models_dir", None)); chat.summarizer = sc
                    syn = Synthesizer(chat.index, chat.system, title_map=chat._title, k_articles=8, per_article_words=100000)
                    if subj and not q:
                        q = f"tell me about {subj}"
                    hit = chat.route(subj or q)[1] if (subj or q) else None
                    name = str(hit.get("title", "")) if hit else subj
                    from ..retrieval import section_base
                    pas = syn.passages(q, section_base(name) if name else None)[:80]
                    items = sc.summarize(q, [{"title": str(p.get("title", "")), "text": p["text"], "tier": chat.index.tier_of_title(str(p.get("title", ""))) if hasattr(chat.index, "tier_of_title") else 2} for p in pas], k=int(body.get("k", 6)))
                return self._send(200, {"subject": name, "items": items, "text": srender(items, 4000), "scorer": "trained" if sc.idf else "prior", "read": len(pas)})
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
            if self.path == "/api/fetch_debug":
                from . import library as lib
                return self._send(200, lib.fetch_debug((body.get("url") or "").strip()))
            if self.path == "/api/profile":
                # indicator sheet: overview, latest values vs peers, trend charts, sources
                from . import series
                chat, _ = ensure_loaded(None)
                peers = body.get("peers") or []
                if isinstance(peers, str):
                    peers = [x for x in re.split(r"[,;\n]", peers) if x.strip()]
                with STATE["ask_lock"]:
                    prof = series.profile(chat, (body.get("subject") or "").strip(), peers)
                return self._send(200, prof)
            if self.path == "/api/series":
                # dated numbers for charts: subjects (list or comma string), optional metric; rows from every shard
                from . import series
                chat, _ = ensure_loaded(None)
                subs = body.get("subjects") or body.get("subject") or ""
                if isinstance(subs, str):
                    subs = [x for x in re.split(r"[,;\n]", subs) if x.strip()]
                with STATE["ask_lock"]:
                    rows = series.collect(chat, subs, body.get("metric", ""))
                return self._send(200, {"rows": rows, "text": series.table(rows)})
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
                if kind == "parse":
                    # "read it as": type / subject / attribute → a template in the user's question bank, if the subject
                    # is something the index knows (exact title or a name match) — a mislabel cannot enter
                    from .bank import get_bank, templatize
                    t, sj, at = body.get("type", ""), (body.get("subject") or "").strip(), (body.get("attribute") or "").strip()
                    if not t or not sj:
                        return self._send(400, {"error": "need type and subject"})
                    known = chat._title.get(sj.lower()) is not None or bool(chat.by_name(sj, limit=1)) if hasattr(chat, "by_name") else chat._title.get(sj.lower()) is not None
                    if not known:
                        return self._send(200, {"ok": False, "reason": f"'{sj}' is not an article or a name in this index — check the spelling"})
                    tpl = templatize(q, sj)
                    if "X" not in tpl.split() and "x" not in tpl.split():
                        return self._send(200, {"ok": False, "reason": "the subject must appear in the question for a template to be made"})
                    e = get_bank(d).add(tpl, t, at, note="chat")
                    learn.log(d, {"kind": "parse", "question": q, "type": t, "subject": sj, "attribute": at, "template": tpl})
                    return self._send(200, {"ok": True, "template": e["template"], "bank": get_bank(d).stats()})
                if kind in ("path_down", "path_up"):
                    learn.log(d, {"kind": kind, "question": q, "from": body.get("from", ""), "to": body.get("to", "")})
                    n = chat.memory.mark_edge(body.get("from", ""), body.get("to", ""), kind == "path_up") if getattr(chat, "memory", None) else 0
                    return self._send(200, {"logged": True, "bad_edges": n})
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
            if self.path == "/api/writer":
                ensure_loaded(body.get("model"))
                return self._send(200, {"writer": STATE["writer_name"]})
        except Exception as e:
            import traceback
            tb = traceback.format_exc().strip().splitlines()
            return self._send(500, {"error": f"{type(e).__name__}: {e}", "where": tb[-6:-1]})
        return self._send(404, {"error": "not found"})


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>gramlab</title>
<style>
:root{--bg:#0f1115;--panel:#171a21;--line:#262b36;--fg:#e6e8ee;--mut:#8a93a6;--acc:#5aa9ff;--ok:#4cc38a;--warn:#f5a524;--bad:#ef6b6b}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--fg);display:grid;grid-template-columns:300px 1fr;height:100vh}
aside{background:var(--panel);border-right:1px solid var(--line);padding:16px;overflow:auto}main{display:flex;flex-direction:column;overflow:hidden}
h1{font-size:16px;margin:0 0 12px}h2{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--mut);margin:18px 0 8px}
label.row{display:flex;align-items:center;gap:8px;padding:4px 0;cursor:pointer}label.row small{color:var(--mut);margin-left:auto}
input[type=range]{width:100%}input[type=text],textarea,select{width:100%;background:#0b0d12;color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:8px}
button{background:var(--acc);color:#061021;border:0;border-radius:6px;padding:8px 14px;font-weight:600;cursor:pointer}button.ghost{background:transparent;color:var(--acc);border:1px solid var(--line)}
nav{display:flex;gap:4px;border-bottom:1px solid var(--line);padding:8px 16px}nav button{background:transparent;color:var(--mut);font-weight:500}nav button.on{color:var(--fg);border-bottom:2px solid var(--acc);border-radius:0}
section{display:none;flex:1;overflow:auto;padding:16px}section.on{display:flex;flex-direction:column}
#log{flex:1;overflow:auto;display:flex;flex-direction:column;gap:12px;padding-bottom:12px}.msg{max-width:860px;padding:10px 14px;border-radius:10px;background:var(--panel);border:1px solid var(--line);white-space:pre-wrap}
.msg.you{align-self:flex-end;background:#1d2a3d}.tag{font-size:11px;color:var(--mut);margin-bottom:4px}.tag b{color:var(--acc)}
.ev{margin-top:8px;font-size:12px;color:var(--mut)}.ev span{display:inline-block;background:#0b0d12;border:1px solid var(--line);border-radius:4px;padding:1px 6px;margin:2px 4px 2px 0}
.dir-supported{color:var(--ok)}.dir-reversed{color:var(--bad)}.dir-negated{color:var(--warn)}
.ask{display:flex;gap:8px;margin-top:8px}.ask input{flex:1}
#chat .ask{max-width:860px;width:100%;margin:12px auto 28px;gap:10px}#chat .ask input{font-size:17px;padding:14px 18px;border-radius:12px;border:1px solid var(--acc);background:var(--panel)}#chat .ask button{font-size:15px;padding:0 22px;border-radius:12px}
.path{word-break:break-word;line-height:1.9}.path .pill{cursor:pointer;margin:0 2px 0 6px}.path .pu{font-size:10px;padding:0 5px;margin-right:4px;background:transparent;color:var(--mut);border:1px solid var(--line)}.path .pd{font-size:10px;padding:0 5px;margin-right:4px;background:transparent;color:var(--mut);border:1px solid var(--line)}.acts button{font-size:12px;margin:2px 4px 2px 0}.rd select,.rd input{font-size:12px;margin:0 3px}.rd button{font-size:12px}
table{border-collapse:collapse;width:100%;font-size:12px}td,th{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}th{color:var(--mut);font-weight:500}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px}.card h3{margin:0 0 8px;font-size:13px}
.pill{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11px;background:#0b0d12;border:1px solid var(--line);margin:1px}.pill.on{border-color:var(--ok);color:var(--ok)}.pill.off{color:var(--mut)}
.mut{color:var(--mut)}code{background:#0b0d12;padding:1px 4px;border-radius:4px}
.fb button{margin-right:4px}.fb input{margin:0 4px;font-size:12px}
</style></head><body>
<aside>
 <h1>gramlab <span class="mut" style="font-weight:400">· local</span></h1>
 <div id="sys" class="mut" style="font-size:12px"></div>
 <h2>Chat functions</h2>
 <label class="row"><input type="checkbox" id="o_synth"> synthesize across articles <small>records counted over many articles</small></label>
 <label class="row"><input type="checkbox" id="o_live" checked> read Wikipedia online <small>whole articles; sends the question's words to Wikipedia, never questions about yourself</small></label>
 <label class="row"><input type="checkbox" id="o_exact" checked> exact solvers <small>math · units · dates · WordNet</small></label>
 <label class="row"><input type="checkbox" id="o_evid" checked> evidence + direction <small>records · reversal</small></label>
 <details id="adv"><summary class="mut" style="cursor:pointer;margin:8px 0 4px">Advanced</summary>
 <label class="row"><input type="checkbox" id="o_title" checked> exact title first <small>what is X → article X</small></label>
 <label class="row"><input type="checkbox" id="o_shape" checked> answer-shape check <small>pick a passage that can answer</small></label>
 <label class="row" id="row_writer" style="display:none"><input type="checkbox" id="o_writer"> writer (prose) <small>rewrites the passage with a small LM</small></label>
 <input type="text" id="o_wmodel" value="Qwen/Qwen2.5-0.5B-Instruct" placeholder="HF model id" style="display:none;margin:4px 0 8px;font-size:12px">
 <label class="row">passages searched <small id="v_cand">6</small></label><input type="range" id="o_cand" min="1" max="20" value="6">
 <div class="mut" style="font-size:11px;margin:-2px 0 6px">how many passages are read before one is chosen; more = slower, catches rarer phrasing</div>
 <label class="row">quoted words <small id="v_words">90</small></label><input type="range" id="o_words" min="30" max="300" step="10" value="90">
 <div class="mut" style="font-size:11px;margin:-2px 0 6px">length of the passage quoted in a passage answer</div>
 <label class="row">Analyze-text depth <select id="o_upto" style="margin-left:6px"><option value="">whole board</option><option value="front_end">front end only</option><option value="linker">up to linker</option><option value="entities">up to entities</option><option value="context">up to context</option><option value="skeleton">up to skeleton</option><option value="direction">up to direction</option></select></label>
 <div class="mut" style="font-size:11px;margin:-2px 0 6px">applies to "Look inside a text" only</div>
 <div class="mut" style="margin:8px 0 4px">Language parts</div><div id="comps"></div>
 </details>
</aside>
<main>
 <nav><button class="on" data-t="chat">Chat</button><button data-t="data">Data</button><button data-t="relate">Relations</button><button data-t="predict">Predict</button><button data-t="library">Library</button><button data-t="analyze">Summarize</button><button data-t="projects">Collect</button><button data-t="gym">Training</button></nav>
 <section id="chat" class="on">
  <div id="log"></div>
  <div class="ask"><input type="text" id="q" placeholder="ask: what is gravity · who discovered penicillin · did Fleming discover penicillin · 15% of 80 · 100 km/h in mph"><button id="send">Ask</button></div>
 </section>
 <section id="gym">
  <p class="mut">The system asks itself 10,000 real questions with known answers, grades each answer, and sorts the failures by cause. It pauses while you chat and continues after a restart. The held-out score is the honest one: those 400 questions are never learned from.</p>
  <div class="ask"><button id="gy_go">Start</button><button id="gy_stop">Stop</button><button id="gy_ref">Refresh</button><span id="gy_t" class="mut"></span></div>
  <details id="wb" open style="margin:10px 0"><summary><b>Work board</b> <span class="mut">what the tools leave for each other</span></summary><div id="wb_o" style="margin-top:6px"></div></details>
  <div id="gy_out"></div>
  <h3>Add your own questions</h3>
  <p class="mut">One per line: question | correct answer. They are asked first.</p>
  <textarea id="gy_txt" rows="5" style="width:100%" placeholder="what is the normal resting heart rate for adults | 60 to 100"></textarea>
  <div><button id="gy_add">Add</button> <span id="gy_at" class="mut"></span></div>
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
  <details id="art_numbers" style="margin-top:22px"><summary><b>Numbers found in articles</b></summary>
  <p class="mut">Numbers over time, read from sentences in every mounted shard ("US CPI inflation was 3.4% in December 2023", "Nvidia reported revenue of US$60.9 billion in fiscal 2024"). One line per subject × metric; the table under the chart shows every point with its source and tier. Nothing is interpolated.</p>
  <div class="ask"><input type="text" id="ch_subjects" placeholder="subjects, comma-separated: Nvidia, AMD, Intel  or  US CPI inflation"><input type="text" id="ch_metric" placeholder="metric (optional): revenue, net income, debt…" size="26"><button id="ch_go">Chart</button></div>
  <div class="ask"><input type="text" id="pf_subject" placeholder="indicator sheet for: NVIDIA CORP  ·  Hong Kong  ·  United States"><input type="text" id="pf_peers" placeholder="compare with (optional): ADVANCED MICRO DEVICES INC, INTEL CORP" size="40"><button id="pf_go">Indicator sheet</button></div>
  <div id="ch_out" class="mut"></div>
  </details>
 </section>
 <section id="library">
  <p class="mut">Add your own articles. They go into a personal shard searched beside Wikipedia and the domain shards — full text, no retraining. Fetch a Wikipedia article by title or URL, or paste any text.</p>
  <div class="ask"><input type="text" id="lib_wiki" placeholder="Wikipedia title, or any URL (article, statistics page, PDF): fetched, cleaned, indexed with its source"><select id="lib_project" style="width:170px;flex:none"><option value="">no project</option></select><button id="lib_fetch">Fetch & add</button></div>
  <input type="text" id="lib_title" placeholder="title for pasted text" style="width:100%;margin:6px 0">
  <textarea id="lib_text" rows="8" style="width:100%" placeholder="paste text here"></textarea>
  <div><button id="lib_add">Add pasted text</button></div>
  <h2>In the library</h2><div id="lib_list" class="mut">…</div>
  <h2>Learned from chat</h2><p class="mut">Facts you taught (gate: one sentence, subject named, relation or number with unit/year, supported by a passage or sourced or confirmed) live in the shard <code>bm25_chat</code>, tier 3, and show up in synthesis with their date. Corrections ("this one") are remembered per question; two questions agreeing make a subject rule.</p>
  <div id="learned" class="mut">…</div>
  <h2 style="margin-top:22px">Collections</h2>
  <p class="mut">External data modules: a folder (flash drive, share, project) with documents — .txt/.md (one per file), .jsonl ({"title","text"}), .csv (title,text), .html — and an optional <code>module.json</code> with its options. Scan registers and indexes it into its own shard; switch modules on/off and set how they are read and trusted. The drive can be unplugged afterwards.</p>
  <div class="ask"><input type="text" id="mod_path" placeholder="folder to scan, e.g. E:\research or C:\Users\me\papers"><button id="mod_scan">Scan & index</button></div>
  <div class="ask"><input type="file" id="mod_file" accept=".zip,.jsonl" multiple><button id="mod_upload">Upload zip / jsonl</button><span id="mod_up_status" class="mut"></span></div>
  <p class="mut">Upload: a zip with one or several module folders (each with its .jsonl and module.json, as the collector delivers them) or a single .jsonl. It is unpacked into the data folder, validated by scan, indexed and mounted at once — no restart.</p>
<div id="mod_list" class="mut">…</div>
 </section>
 <section id="projects">
  <p class="mut">A project is a topic the system collects on its own while switched on: seed phrases → Wikipedia search → each candidate page is read and judged against the project's vocabulary (seeds + the distinctive words of accepted pages; rejected pages count against) → accepted pages become a data module shard (tier 2 Wikipedia, 1 official statistics/government, 3 other) → the article's links and its references on allowed domains join the queue → the learned terms become new searches. One request per domain per 10 s, robots.txt honoured, only allowed domains. 👍/👎 on a page moves what it learns; right-click a path link to send it here as a seed.</p>
  <div class="ask"><input type="text" id="pj_name" placeholder="project name, e.g. nyc-housing" size="18"><input type="text" id="pj_seeds" placeholder="seeds: new york real estate - nyc housing - inheritance tax rates 2026 - taxes new york"><button id="pj_create">Create / add seeds</button></div>
  <div class="ask"><input type="text" id="pj_domains" placeholder="extra allowed domains (optional): nyc.gov tax.ny.gov furmancenter.org"><input type="number" id="pj_threshold" placeholder="threshold 0.18" step="0.01" style="width:110px"><input type="number" id="pj_delay" placeholder="delay s" style="width:80px"><input type="number" id="pj_max" placeholder="max pages" style="width:90px"></div>
  <div class="ask"><input type="text" id="pj_exclude" placeholder="exclude — a page with any of these is dropped: school district, village, hamlet, strike, election"><input type="text" id="pj_must" placeholder="must mention one of: New York City, Manhattan, Brooklyn, Queens, Bronx, Staten Island"></div>
  <div class="ask"><input type="text" id="pj_topic" placeholder="topic words a page TITLE may carry (besides the seeds' own): rent, landlord, tenant, property, zoning, mortgage, apartment, estate, levy"></div>
  <div id="pj_list" class="mut">…</div>
  <h3 style="margin-top:18px">Backups</h3>
  <div class="mut" style="margin-bottom:6px">Snapshots of everything the system produces itself — collected pages, project state, what it learned from chat, the summarizer weights — in <code>gramlab-data\backups\</code>. One is taken automatically every 6 hours while the collector runs and at each start; the newest 12 are kept (a label containing <b>keep</b> is never pruned). Restore puts a snapshot back and rebuilds the module shards; the state before the restore is snapshotted first. The big downloaded indexes are not included — they come from Kaggle again.</div>
  <div class="row"><input type="text" id="bk_label" placeholder="label (optional)" size="16"> <button id="bk_create">Back up now</button> <input type="text" id="bk_to" placeholder="copy newest to folder, e.g. D:\" size="22"> <button id="bk_copy">Copy</button></div>
  <div id="bk_list" class="mut"></div>
  <h3 style="margin-top:18px">Copy to USB</h3>
  <p class="mut">A complete copy with its own start file. It runs on another Windows computer with nothing installed. Run it again to refresh the copy.</p>
  <div class="row"><input type="text" id="pt_to" value="D:\\" size="22" aria-label="drive or folder"> <button id="pt_go">Copy to USB</button> <span id="pt_s" class="mut"></span></div>
 </section>
 <section id="analyze">
  <div class="mut" style="margin-bottom:6px">Upload a .txt/.md or paste below. The extract is by role — <b>claim</b> (the most connected sentence with a claim cue), <b>support</b> (specific sentences that share its vocabulary) — and every pick shows its scores.</div>
  <div class="row"><input type="file" id="sm_file" accept=".txt,.md,.text"> <label>mode <select id="sm_mode"><option value="auto" selected>auto (frames for essays)</option><option value="frames">argument frames</option><option value="condensed">condensed</option><option value="extract">extract only</option></select></label> <label>sentences <select id="sm_k"><option>2</option><option selected>3</option><option>4</option><option>5</option><option>7</option></select></label> <button id="sm_run">Summarize</button> <span id="sm_t" class="mut"></span></div>
  <textarea id="sm_txt" rows="7" placeholder="…or paste the text here"></textarea>
  <div id="sm_out"></div>
  <details style="margin-top:22px"><summary><b>Look inside a text</b> <span class="mut">who did what to whom, entities, sentence structure</span></summary>
  <textarea id="txt" rows="8" placeholder="paste a paragraph, an abstract, a chapter…"></textarea>
  <div style="margin:8px 0"><button id="run">Analyze</button> <span id="an_t" class="mut"></span></div>
  <div id="an_out" class="grid"></div>
  </details>
 </section>
</main>
<script>
const $=s=>document.querySelector(s);const esc=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
let COMPS=[];
function opts(){const comps=COMPS.filter(c=>$('#c_'+c.name).checked).map(c=>c.name);
 return {mode:$('#o_synth').checked?'synthesize':'passage',live:$('#o_live').checked,exact:$('#o_exact').checked,title_first:$('#o_title').checked,shape_check:$('#o_shape').checked,evidence:$('#o_evid').checked,writer:$('#o_writer').checked,
  candidates:+$('#o_cand').value,max_words:+$('#o_words').value,components:comps.length===COMPS.length?null:comps}}
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{document.querySelectorAll('nav button,section').forEach(x=>x.classList.remove('on'));b.classList.add('on');$('#'+b.dataset.t).classList.add('on')});
$('#sm_file').onchange=e=>{const f=e.target.files[0];if(!f)return;const rd=new FileReader();rd.onload=()=>{$('#sm_txt').value=rd.result;$('#sm_t').textContent=f.name+' · '+rd.result.split(/\s+/).length+' words'};rd.readAsText(f);};
$('#sm_run').onclick=async()=>{const t=$('#sm_txt').value.trim();if(!t)return;$('#sm_t').textContent='…';const r=await post('/api/summarize_text',{text:t,k:+$('#sm_k').value,mode:$('#sm_mode').value,title:($('#sm_file').files[0]||{}).name||''});$('#sm_t').textContent=`${r.genre} · ${r.sentences} sentences · ${r.scorer} scorer`;
 const c=r.condensed||{};const fr=r.frames||{};const summ=r.summary||c.abstract||r.abstract;$('#sm_out').innerHTML=`<div class="card"><div><b>Summary</b> <small class="mut">${esc(r.mode)} · ${Math.round(100*(summ||'').split(/\s+/).length/Math.max(1,t.split(/\s+/).length))}% of the text</small></div><div style="margin:6px 0">${esc(summ)}</div>`+(r.mode==='frames'?`<div class="mut" style="font-size:12px;margin-bottom:6px">${(fr.slots||[]).map(sl=>`<div><span class="tag">${esc(sl.role)}</span> ← ${esc((sl.from||[]).join(' | '))} <small>[${(sl.rules||[]).map(esc).join('; ')||'unchanged'}]</small></div>`).join('')}</div>`:'')+`
 <details><summary class="mut">how it was made: picked sentences and every rewrite rule</summary>`+(r.items||[]).map(it=>`<div><span class="tag">${esc(it.role)}</span> ${esc(it.sentence)} <small class="mut">[${esc(it.why)}]</small></div>`).join('')+`<div style="margin-top:6px">`+(c.edits||[]).map(e=>`<div class="mut">→ ${esc(e.to)} <small>[${(e.rules||[]).map(esc).join('; ')||'unchanged'}]</small></div>`).join('')+`</div></details>
 <div class="mut" style="margin-top:6px">keywords: ${(r.keywords||[]).map(esc).join(', ')}<br>${esc(r.why)}</div></div>`;};
$('#o_cand').oninput=e=>$('#v_cand').textContent=e.target.value;$('#o_words').oninput=e=>$('#v_words').textContent=e.target.value;
async function status(){const s=await (await fetch('/api/status')).json();COMPS=s.components;
 $('#sys').innerHTML=`data: <code>${esc(s.data_dir)}</code><br>models ${s.models?'✓':'✗'} · index ${s.index?'✓ '+s.index_size.toLocaleString()+' passages':'✗'} · WordNet ${s.wordnet?'✓':'✗'} · picker ${s.picker?'✓':'✗'} · writer ${s.writer?esc(s.writer):'off'}`;
 if(s.torch||s.writer){$('#row_writer').style.display='';$('#o_wmodel').style.display='';}
 $('#comps').innerHTML=s.components.map(c=>`<label class="row"><input type="checkbox" id="c_${c.name}" ${c.name==='writer'?'':'checked'}> ${c.name}<small title="${esc(c.benchmark)}">${esc(c.value??'')}</small></label>`).join('');}
function add(cls,html){const d=document.createElement('div');d.className='msg '+cls;d.innerHTML=html;$('#log').appendChild(d);$('#log').scrollTop=1e9;return d}
async function post(u,b){return await (await fetch(u,{method:'POST',body:JSON.stringify(b||{})})).json()}
async function modList(reg){try{const r=reg||await post('/api/modules',{action:'list'});const M=r.modules||{};const names=Object.keys(M);
 $('#mod_list').innerHTML=names.length?names.map(n=>{const m=M[n];return `<div style="margin:6px 0;padding:6px;border:1px solid #ccc"><b>${esc(n)}</b> <small>${m.documents||0} docs · ${m.passages||0} passages · built ${esc(m.built||'-')} · <code>${esc(m.path||'')}</code></small><br>
 <label><input type="checkbox" data-n="${esc(n)}" data-k="enabled" ${m.enabled!==false?'checked':''}> enabled</label>
 domain <select data-n="${esc(n)}" data-k="domain">${['general','medical','chemfood','finance','it'].map(x=>`<option ${m.domain===x?'selected':''}>${x}</option>`).join('')}</select>
 tier <select data-n="${esc(n)}" data-k="tier">${[1,2,3].map(x=>`<option ${String(m.tier)===String(x)?'selected':''}>${x}</option>`).join('')}</select>
 weight <input type="number" step="0.1" min="0.2" max="3" value="${m.weight||1.2}" data-n="${esc(n)}" data-k="weight" style="width:60px">
 chunk <input type="number" step="10" min="40" max="400" value="${m.chunk_words||100}" data-n="${esc(n)}" data-k="chunk_words" style="width:60px">
 <button data-b="${esc(n)}">rebuild</button> <button data-r="${esc(n)}">remove</button></div>`}).join(''):'no modules yet — scan a folder';
 $('#mod_list').querySelectorAll('[data-k]').forEach(el=>el.onchange=async()=>{const v=el.type==='checkbox'?el.checked:el.value;const rr=await post('/api/modules',{action:'set',name:el.dataset.n,[el.dataset.k]:v});if(rr.error)alert(rr.error);});
 $('#mod_list').querySelectorAll('[data-b]').forEach(b=>b.onclick=async()=>{b.textContent='building…';const rr=await post('/api/modules',{action:'build',name:b.dataset.b});if(rr.error)alert(rr.error);modList(rr);});
 $('#mod_list').querySelectorAll('[data-r]').forEach(b=>b.onclick=async()=>{const rr=await post('/api/modules',{action:'remove',name:b.dataset.r});modList(rr);});
}catch(e){$('#mod_list').textContent=String(e);}}
async function modUpload(){const files=[...$('#mod_file').files];if(!files.length)return;const st=$('#mod_up_status');
 for(const f of files){st.textContent='uploading '+f.name+'…';const b64=await new Promise((res,rej)=>{const r=new FileReader();r.onload=()=>res(r.result.split(',')[1]);r.onerror=rej;r.readAsDataURL(f);});
  const rr=await post('/api/modules',{action:'upload',filename:f.name,data_b64:b64});if(rr.error){alert(rr.error);st.textContent='failed: '+f.name;}else{st.textContent='mounted: '+(rr.found||[]).join(', ');modList(rr);}}}
document.addEventListener('DOMContentLoaded',()=>{$('#mod_upload').onclick=modUpload;$('#mod_scan').onclick=async()=>{$('#mod_list').textContent='scanning and indexing…';const rr=await post('/api/modules',{action:'scan',path:$('#mod_path').value.trim()});if(rr.error)alert(rr.error);modList(rr);};modList();});
async function libList(){try{const r=await post('/api/library',{});$('#lib_list').innerHTML=(r.documents||[]).map(d=>`<div>${esc(d.title)} <small>(${d.words} words · ${esc(d.added)} · ${esc(d.source||'pasted')})</small> <button data-f="${esc(d.title)}">remove</button></div>`).join('')||'nothing yet';
 $('#lib_list').querySelectorAll('button').forEach(b=>b.onclick=async()=>{await post('/api/forget',{title:b.dataset.f});libList();});}catch(e){$('#lib_list').textContent=String(e);}}
function drawSeries(rows){
 const groups={};rows.forEach(r=>{const k=r.subject+' — '+r.metric+(r.unit?' ('+r.unit+')':'');(groups[k]=groups[k]||[]).push(r);});
 const keys=Object.keys(groups);if(!keys.length)return '<div>no dated numbers found for that — the article has no sentences with a number, a unit and a date</div>';
 const byUnit={};keys.forEach(k=>{const u=groups[k][0].unit||'';(byUnit[u]=byUnit[u]||[]).push(k);});
 let h='';const colors=['#2563eb','#dc2626','#16a34a','#d97706','#7c3aed','#0891b2','#be185d','#4b5563'];
 Object.keys(byUnit).forEach(u=>{const ks=byUnit[u];const W=760,H=300,L=70,R=20,T=20,B=50;
  const pts=ks.flatMap(k=>groups[k]);const xs=[...new Set(pts.map(p=>p.sort))].sort();const vals=pts.map(p=>p.value);
  let lo=Math.min(...vals),hi=Math.max(...vals);if(lo>0&&lo<hi*0.5)lo=0;if(hi===lo){hi=lo+1;}
  const X=i=>L+(xs.length===1?(W-L-R)/2:(W-L-R)*i/(xs.length-1)),Y=v=>T+(H-T-B)*(1-(v-lo)/(hi-lo));
  const fmt=v=>Math.abs(v)>=1e12?(v/1e12).toFixed(2)+'T':Math.abs(v)>=1e9?(v/1e9).toFixed(1)+'B':Math.abs(v)>=1e6?(v/1e6).toFixed(1)+'M':Math.abs(v)>=1e3?(v/1e3).toFixed(1)+'k':(+v.toFixed(2)).toString();
  let svg=`<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;background:#fff;border:1px solid #ddd">`;
  for(let g=0;g<=4;g++){const v=lo+(hi-lo)*g/4,y=Y(v);svg+=`<line x1="${L}" x2="${W-R}" y1="${y}" y2="${y}" stroke="#eee"/><text x="${L-6}" y="${y+4}" font-size="11" text-anchor="end" fill="#555">${fmt(v)}</text>`;}
  xs.forEach((x,i)=>{if(xs.length<=14||i%Math.ceil(xs.length/14)===0)svg+=`<text x="${X(i)}" y="${H-B+16}" font-size="11" text-anchor="middle" fill="#555">${esc(x.replace('-00',''))}</text>`;});
  ks.forEach((k,ki)=>{const c=colors[ki%colors.length];const g=groups[k].slice().sort((a,b)=>a.sort<b.sort?-1:1);
   const d=g.map((p,i)=>(i?'L':'M')+X(xs.indexOf(p.sort))+' '+Y(p.value)).join(' ');
   if(g.length>1)svg+=`<path d="${d}" fill="none" stroke="${c}" stroke-width="2"/>`;
   g.forEach(p=>{svg+=`<circle cx="${X(xs.indexOf(p.sort))}" cy="${Y(p.value)}" r="${p.tier<=1?4:3}" fill="${c}"><title>${esc(k)}: ${esc(p.text)} (${esc(p.date)}) — ${esc(p.source)}, tier ${p.tier}</title></circle>`;});
   svg+=`<rect x="${L+10+ki*180}" y="${H-18}" width="10" height="10" fill="${c}"/><text x="${L+24+ki*180}" y="${H-9}" font-size="11" fill="#333">${esc(k)}</text>`;});
  svg+='</svg>';h+=`<div style="margin:8px 0"><div class="mut">unit: ${esc(u||'count')}</div>${svg}</div>`;});
 h+='<table style="font-size:12px;border-collapse:collapse"><tr><th>subject</th><th>metric</th><th>date</th><th>value</th><th>source</th><th>tier</th></tr>'+rows.map(r=>`<tr><td>${esc(r.subject)}</td><td>${esc(r.metric)}</td><td>${esc(r.date)}</td><td style="text-align:right">${esc(r.text)}</td><td title="${esc(r.sentence)}">${esc(r.source)}</td><td>${r.tier}</td></tr>`).join('')+'</table>';
 return h;}
function fmtv(v){return Math.abs(v)>=1e12?(v/1e12).toFixed(2)+'T':Math.abs(v)>=1e9?(v/1e9).toFixed(1)+'B':Math.abs(v)>=1e6?(v/1e6).toFixed(1)+'M':Math.abs(v)>=1e3?(v/1e3).toFixed(1)+'k':(+v.toFixed(2)).toString();}
function drawProfile(p){
 let h=`<div class="sheet"><h2 style="margin:4px 0">${esc(p.title||p.subject)} — indicator sheet</h2>`;
 if(p.overview)h+=`<p>${esc(p.overview)}</p>`;
 if(!p.latest.length)return h+`<p>no dated numbers stored for “${esc(p.subject)}” — add a data module or teach facts with sources</p></div>`;
 const names=[p.subject].concat(p.peers||[]);
 h+='<table><tr><th>indicator</th>'+names.map(n=>`<th>${esc(n)}</th>`).join('')+'<th>as of</th><th>source</th></tr>';
 p.table.forEach(r=>{h+=`<tr><td>${esc(r.metric)}${r.unit?' ('+esc(r.unit)+')':''}</td>`+names.map(n=>{const v=r.values[n];return `<td style="text-align:right">${v?esc(v.text):'—'}</td>`;}).join('')+`<td>${esc((r.values[p.subject]||{}).date||'')}</td><td></td></tr>`;});
 h+='</table>';
 h+='<table style="margin-top:8px"><tr><th>indicator</th><th>latest</th><th>previous</th><th>change</th><th>points</th><th>source · tier</th></tr>'+p.latest.map(l=>`<tr><td>${esc(l.metric)}</td><td style="text-align:right"><b>${esc(l.text)}</b> <small>${esc(l.date)}</small></td><td style="text-align:right">${esc(l.prev_text)} <small>${esc(l.prev_date)}</small></td><td style="text-align:right">${l.change_pct===null?'':(l.change_pct>0?'+':'')+l.change_pct+'%'}</td><td>${l.points}</td><td>${esc(l.source)} · ${l.tier}</td></tr>`).join('')+'</table>';
 if(p.trends.length){h+='<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:10px;margin-top:10px">';
  p.trends.forEach(t=>{const W=360,H=170,L=56,R=10,T=18,B=28;const xs=t.points.map(q=>q.sort);const vals=t.points.map(q=>q.value);let lo=Math.min(...vals),hi=Math.max(...vals);if(lo>0&&lo<hi*0.5)lo=0;if(hi===lo)hi=lo+1;
   const X=i=>L+(xs.length===1?(W-L-R)/2:(W-L-R)*i/(xs.length-1)),Y=v=>T+(H-T-B)*(1-(v-lo)/(hi-lo));
   let svg=`<svg viewBox="0 0 ${W} ${H}" style="width:100%;background:#fff;border:1px solid #ddd"><text x="${L}" y="12" font-size="12" font-weight="600" fill="#222">${esc(t.metric)}${t.unit?' ('+esc(t.unit)+')':''}</text>`;
   for(let g=0;g<=2;g++){const v=lo+(hi-lo)*g/2,y=Y(v);svg+=`<line x1="${L}" x2="${W-R}" y1="${y}" y2="${y}" stroke="#eee"/><text x="${L-4}" y="${y+4}" font-size="10" text-anchor="end" fill="#555">${fmtv(v)}</text>`;}
   svg+=`<path d="${t.points.map((q,i)=>(i?'L':'M')+X(i)+' '+Y(q.value)).join(' ')}" fill="none" stroke="#2563eb" stroke-width="2"/>`;
   t.points.forEach((q,i)=>{svg+=`<circle cx="${X(i)}" cy="${Y(q.value)}" r="3" fill="#2563eb"><title>${esc(q.text)} (${esc(q.date)}) — ${esc(q.source)}, tier ${q.tier}</title></circle>`;});
   svg+=`<text x="${L}" y="${H-10}" font-size="10" fill="#555">${esc(t.points[0].date)}</text><text x="${W-R}" y="${H-10}" font-size="10" text-anchor="end" fill="#555">${esc(t.points[t.points.length-1].date)}: ${esc(t.points[t.points.length-1].text)}</text></svg>`;
   h+=`<div>${svg}</div>`;});h+='</div>';}
 h+=`<p class="mut" style="margin-top:8px">sources: ${p.sources.map(s=>esc(s.source)+' (tier '+s.tier+')').join('; ')} · ${p.n_rows} dated numbers read; nothing estimated or interpolated</p></div>`;
 return h;}
async function profileSheet(){const s=$('#pf_subject').value.trim();if(!s)return;$('#ch_out').innerHTML='…';
 try{const r=await post('/api/profile',{subject:s,peers:$('#pf_peers').value.trim()});$('#ch_out').innerHTML=r.error?esc(r.error):drawProfile(r);}catch(e){$('#ch_out').textContent=String(e);}}
async function chart(){const subs=$('#ch_subjects').value.trim();if(!subs)return;$('#ch_out').innerHTML='…';
 try{const r=await post('/api/series',{subjects:subs,metric:$('#ch_metric').value.trim()});$('#ch_out').innerHTML=r.error?esc(r.error):drawSeries(r.rows||[]);}catch(e){$('#ch_out').textContent=String(e);}}
async function bkList(){try{const r=await post('/api/backup',{action:'list'});const B=r.backups||[];$('#bk_list').innerHTML=B.length?B.map(b=>`<div style="margin:3px 0">${esc(b.name)} <small>· ${(b.zipped/1048576).toFixed(1)} MB · ${esc(b.when||b.mtime)} · ${Object.entries(b.projects||{}).map(([k,v])=>k+' '+v.accepted).join(', ')}</small> <button data-bk="${esc(b.name)}" class="bk_restore">restore</button></div>`).join(''):'<div>no snapshot yet</div>';
 document.querySelectorAll('.bk_restore').forEach(b=>b.onclick=async()=>{if(!confirm('Restore '+b.dataset.bk+'? The current state is snapshotted first.'))return;b.textContent='…';const r=await post('/api/backup',{action:'restore',name:b.dataset.bk});alert(r.error?('failed: '+r.error):('restored '+r.restored+' (previous state saved as '+r.before+')'));bkList();pjList();});}catch(e){$('#bk_list').textContent='backups: '+e;}}
$('#bk_create').onclick=async()=>{$('#bk_create').textContent='…';const r=await post('/api/backup',{action:'create',label:$('#bk_label').value});$('#bk_create').textContent='Back up now';if(r.error)alert(r.error);bkList();};
$('#bk_copy').onclick=async()=>{const r=await post('/api/backup',{action:'copy',to:$('#bk_to').value});alert(r.error?('failed: '+r.error):('copied '+r.copied+' → '+r.to));};
let PTW=0;
async function ptShow(r){r=r||await post('/api/portable');const gb=x=>((x||0)/1e9).toFixed(1);$('#pt_s').textContent=r.error||(r.state==='idle'?'':r.state==='running'?`${r.message} … ${r.total?`${gb(r.done)} of ${gb(r.total)} GB`:''}`:`${r.state}: ${r.message}${r.state==='done'?' → '+r.target:''}`);clearTimeout(PTW);if(r.state==='running')PTW=setTimeout(ptShow,3000)}
$('#pt_go').onclick=async()=>ptShow(await post('/api/portable',{action:'start',to:$('#pt_to').value}));
async function pjList(){ ptShow();bkList();try{const r=await post('/api/projects',{action:'list'});const P=r.projects||[];if(!P.length){$('#pj_list').innerHTML='<div>no projects yet</div>';return;}
 $('#pj_list').innerHTML=P.map(p=>`<div class="pj" data-n="${esc(p.name)}" style="border:1px solid var(--line);border-radius:8px;padding:8px;margin:8px 0">
  <div><b>${esc(p.name)}</b> ${p.enabled?'<span class="pill on">running</span>':'<span class="pill off">off</span>'} · accepted ${p.accepted} · rejected ${p.rejected} · queue ${p.frontier} · last ${esc(p.last||'—')}
   <button data-a="${p.enabled?'stop':'start'}">${p.enabled?'stop':'start'}</button> <button data-a="step">one step</button> <button data-a="build">rebuild shard</button> <button data-a="rejudge" title="re-score stored pages with the current gate; demote the ones that fail">re-judge</button> <button data-a="reset_learning">reset learned terms</button> <button data-a="sheet">indicator sheet</button></div>
  <div class="mut">seeds: ${p.seeds.map(esc).join(' · ')}${(p.exclude||[]).length?' · exclude: '+p.exclude.map(esc).join(', '):''}${(p.must||[]).length?' · must mention: '+p.must.map(esc).join(', '):''}</div>
  <div class="mut">learned terms: ${p.learned_terms.map(t=>esc(t[0])+' '+t[1]).join(', ')||'—'}${p.negative_terms.length?' · against: '+p.negative_terms.map(t=>esc(t[0])).join(', '):''}</div>
  ${p.pages.length?'<div style="margin-top:6px">found:</div>'+p.pages.map(g=>`<div>· <a href="${esc(g.url)}" target="_blank">${esc(g.title)}</a> <small>tier ${g.tier}, ${g.words} words</small> <button data-a="up" data-u="${esc(g.url)}">👍</button><button data-a="down" data-u="${esc(g.url)}">👎</button> <button data-a="ask" data-q="${esc(g.title)}">ask</button></div>`).join(''):''}
  ${p.next.length?'<div style="margin-top:6px" class="mut">next in queue: '+p.next.map(n=>esc(n.title||n.url)+' ('+n.score+')').join(' · ')+'</div>':''}
  <details><summary class="mut">log</summary><pre style="font-size:11px">${esc(p.log.join('\n'))}</pre></details></div>`).join('');
 $('#pj_list').querySelectorAll('button').forEach(b=>b.onclick=async()=>{const n=b.closest('.pj').dataset.n;const a=b.dataset.a;
  if(a==='ask'){document.querySelector('nav button[data-t="chat"]').click();$('#q').value='tell me about '+b.dataset.q;ask();return;}
  if(a==='sheet'){document.querySelector('nav button[data-t="data"]').click();$('#art_numbers').open=true;$('#pf_subject').value=n;profileSheet();return;}
  if(a==='up'||a==='down'){await post('/api/projects',{action:'feedback',name:n,url:b.dataset.u,good:a==='up'});}
  else{b.textContent='…';await post('/api/projects',{action:a,name:n});}
  pjList();});}catch(e){$('#pj_list').textContent=String(e);}}
async function pjCreate(){const name=$('#pj_name').value.trim();if(!name)return;const body={action:'create',name,seeds:$('#pj_seeds').value,domains:$('#pj_domains').value,threshold:$('#pj_threshold').value||null,delay:$('#pj_delay').value||null,max_pages:$('#pj_max').value||null};if($('#pj_exclude').value.trim())body.exclude=$('#pj_exclude').value;if($('#pj_must').value.trim())body.must=$('#pj_must').value;if($('#pj_topic').value.trim())body.topic_words=$('#pj_topic').value;const r=await post('/api/projects',body);if(r.error)alert(r.error);$('#pj_seeds').value='';pjList();}
setInterval(()=>{if(document.querySelector('#projects.on'))pjList();},15000);
async function learnedList(){try{const r=await post('/api/feedback',{kind:'list'});let h='';
 h+=(r.facts||[]).map(f=>`<div>${f.superseded?'<s>':''}${esc(f.text)}${f.superseded?'</s>':''} <small>(${esc(f.status)}, tier ${f.tier}${f.year?', '+f.year:''}${f.source?', <a href="'+esc(f.source)+'">source</a>':''})</small> <button data-x="${esc(f.text)}">forget</button></div>`).join('')||'<div>no facts yet</div>';
 const Q=r.queries||{};h+=Object.keys(Q).map(k=>`<div>“${esc(k)}” → ${esc(Q[k].title)} <small>(${Q[k].n}×)</small></div>`).join('');
 const S=r.subjects||{};h+=Object.keys(S).filter(k=>S[k].n>=2).map(k=>`<div><b>${esc(k)}</b> means ${esc(S[k].title)} <small>(${S[k].n} questions)</small></div>`).join('');
 const B=r.bad_edges||[];if(B.length)h+='<div style="margin-top:6px">hidden links (× in a path): '+B.map(e=>`<span class="pill off">${esc(e[0])} → ${esc(e[1])} <button data-f="${esc(e[0])}" data-t="${esc(e[1])}">restore</button></span>`).join(' ')+'</div>';
 $('#learned').innerHTML=h;$('#learned').querySelectorAll('button').forEach(b=>b.onclick=async()=>{if(b.dataset.f!==undefined){await post('/api/feedback',{kind:'path_up',question:'',from:b.dataset.f,to:b.dataset.t});}else{await post('/api/feedback',{kind:'forget_fact',text:b.dataset.x});}learnedList();});}catch(e){$('#learned').textContent=String(e);}}
async function libAdd(body){const r=await post('/api/add',body);if(r.error){alert(r.error);return;}add('',`<span class="mut">added “${esc(r.added)}” (${r.words} words) — library now ${r.documents} documents, ${r.passages} passages</span>`);libList();}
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
document.addEventListener('DOMContentLoaded',()=>{$('#lib_fetch').onclick=()=>libAdd({wiki:$('#lib_wiki').value.trim(),project:$('#lib_project').value});$('#pj_create').onclick=pjCreate;pjList();(async()=>{try{const pr=await post('/api/projects',{action:'list'});(pr.projects||[]).forEach(p=>{const o=document.createElement('option');o.value=p.name;o.textContent='→ project '+p.name;$('#lib_project').appendChild(o);});}catch(e){}})();$('#ch_go').onclick=chart;$('#pf_go').onclick=profileSheet;$('#pf_subject').addEventListener('keydown',e=>{if(e.key==='Enter')profileSheet();});$('#ch_subjects').addEventListener('keydown',e=>{if(e.key==='Enter')chart();});
$('#lib_add').onclick=()=>libAdd({title:$('#lib_title').value.trim(),text:$('#lib_text').value});libList();learnedList();});
async function ask(){const q=$('#q').value.trim();if(!q)return;$('#q').value='';add('you',esc(q));const w=add('',`<span class="mut">…</span>`);
 const o=opts();const r=await (await fetch('/api/ask',{method:'POST',body:JSON.stringify({question:q,opts:o,writer:o.writer,writer_model:$('#o_wmodel').value})})).json();
 if(r.error){w.innerHTML=`<span class="dir-reversed">${esc(r.error)}</span>`;return}
 let h=`<div class="tag"><b>${esc(r.kind)}</b> · ${esc(r.qtype)}${r.title?' · read: <b>'+(/read online/.test(r.why)?`<a href="https://en.wikipedia.org/wiki/${encodeURIComponent(r.title.replace(/ /g,'_'))}" target="_blank" rel="noopener">${esc(r.title)}</a>`:esc(r.title))+'</b> · '+esc(r.why):''} · ${r.seconds}s</div>${esc(r.text)}`;
 if(r.direction)h+=`<div class="ev">direction: <span class="dir-${r.direction}">${r.direction}</span></div>`;
 if(r.path&&r.path.spine&&(r.path.spine.length>1||(r.path.branches||[]).length))h+=`<div class="ev path">path: <b>${r.path.spine.map(esc).join(' → ')}</b> <button class="pd" data-from="${esc(r.path.spine[0])}" data-to="${esc(r.path.spine[1]||'')}" title="this chain is wrong — hide it and log">👎</button>${(r.path.branches||[]).length?'<br>related: '+r.path.branches.map(b=>b[2]==='hidden'?`<span class="pill off" style="text-decoration:line-through" title="you hid this link">${esc(b[1])}</span><button class="pu" data-from="${esc(b[0])}" data-to="${esc(b[1])}" title="restore this link">↺</button>`:`<span class="pill on" data-q="${esc(b[2]==='concept'?(b[1].toLowerCase()+' of '+b[0]):b[1])}" title="${esc(b[2]==='concept'?b[1]+' of '+b[0]:'about '+b[1])}">${esc(b[1])}${b[2]==='concept'?' <small>of '+esc(b[0])+'</small>':''}</span><button class="pd" data-from="${esc(b[0])}" data-to="${esc(b[1])}" title="irrelevant link — hide it and log">×</button>`).join(' '):''}</div>`;
 if(r.actions&&r.actions.length)h+=`<div class="ev acts">go deeper: ${r.actions.map((a,i)=>`<button data-i="${i}">${esc(a.label)}</button>`).join(' ')}</div>`;
 if(r.evidence&&r.evidence.length)h+=`<div class="ev">evidence: ${r.evidence.map(e=>`<span>${esc(e[0])} → ${esc(e[1])} → ${esc(e[2])}${e[3]!=='asserted'?' ['+esc(e[3])+']':''}</span>`).join('')}</div>`;
 if(r.trace&&r.trace.length)h+=`<div class="ev">ran: ${r.trace.map(t=>`<span class="pill ${String(t[1]).startsWith('skipped')?'off':'on'}">${esc(t[0])} ${t[2]?t[2]+'s':''}</span>`).join('')}</div>`;
 if(r.parse&&r.parse.type)h+=`<div class="ev rd">read as: <b>${esc(r.parse.type)}</b>${r.parse.attribute?' · '+esc(r.parse.attribute):''}${r.parse.subject?' · subject “'+esc(r.parse.subject)+'”':''} <span class="mut">(${r.parse.confidence>=1?'rule':r.parse.confidence>=0.8?'learned shape':r.parse.confidence>=0.6?'guess':'not understood'})</span> — wrong? <select class="rd_t"><option value="">type…</option>${['definition','identity','quantity','aspect','place','distance','instances','manner','reason','yesno','pathway'].map(t=>`<option>${t}</option>`).join('')}</select><input class="rd_s" placeholder="subject" size="14"><input class="rd_a" placeholder="attribute (population, border, revenue…)" size="22"><button data-k="parse">read it so</button></div>`;
 h+=`<div class="ev fb"><button data-k="up" title="right answer — remember this article for this question">👍</button><button data-k="down" title="wrong — logged; a learned answer is unlearned">👎</button> <input type="text" class="fbt" placeholder="it should read the article titled…"><button data-k="pick">this one</button> <input type="text" class="fbf" placeholder="teach a fact: 'Hong Kong's GDP grew by 3.1% in the third quarter of 2026.'"><input type="text" class="fbs" placeholder="source URL — fetched, stored, and the fact is checked against it" size="18"><select class="fbp" title="also feed this page to a project"><option value="">no project</option></select><button data-k="fact">teach</button><span class="fbr mut"></span></div>`;
 w.innerHTML=h;
 (async()=>{try{const pr=await post('/api/projects',{action:'list'});const sel=w.querySelector('.fbp');if(sel)(pr.projects||[]).forEach(p=>{const o=document.createElement('option');o.value=p.name;o.textContent='→ project '+p.name;sel.appendChild(o);});}catch(e){}})();
 w.querySelectorAll('.path .pill').forEach(el=>{el.onclick=()=>{const t=el.dataset.q;$('#q').value=(/ of /.test(t)?'what is the '+t:'tell me about '+t);ask();};
  el.oncontextmenu=async ev=>{ev.preventDefault();const r=await post('/api/projects',{action:'list'});const P=r.projects||[];if(!P.length){alert('create a project first (Collect tab)');return;}const n=P.length===1?P[0].name:prompt('add “'+el.dataset.q+'” as a seed to which project? '+P.map(p=>p.name).join(', '),P[0].name);if(!n)return;await post('/api/projects',{action:'add_seed',name:n,seed:el.dataset.q});el.title='seed added to '+n;el.style.outline='1px solid var(--acc)';};});
 w.querySelectorAll('.path .pu').forEach(el=>el.onclick=async()=>{await post('/api/feedback',{kind:'path_up',question:q,from:el.dataset.from,to:el.dataset.to});el.previousElementSibling.style.textDecoration='none';el.previousElementSibling.classList.remove('off');el.previousElementSibling.classList.add('on');el.remove();});
 w.querySelectorAll('.path .pd').forEach(el=>el.onclick=async()=>{await post('/api/feedback',{kind:'path_down',question:q,from:el.dataset.from,to:el.dataset.to});el.previousElementSibling&&el.previousElementSibling.classList&&el.previousElementSibling.classList.contains('pill')?el.previousElementSibling.remove():null;el.textContent='hidden';el.disabled=true;});
 w.querySelectorAll('.acts button').forEach(el=>el.onclick=async()=>{const a=r.actions[+el.dataset.i];
  if(a.kind==='chart'){document.querySelector('nav button[data-t="data"]').click();$('#art_numbers').open=true;$('#ch_subjects').value=a.subject;$('#ch_metric').value=a.metric||'';chart();}
  else if(a.kind==='profile'){document.querySelector('nav button[data-t="data"]').click();$('#art_numbers').open=true;$('#pf_subject').value=a.subject;$('#pf_peers').value='';profileSheet();}
  else if(a.kind==='inspect'){const ww=add('',`<span class="mut">inspecting ${esc(a.subject)} as ${esc(a.frame)}…</span>`);const rr=await post('/api/inspect',{frame:a.frame,subject:a.subject});ww.innerHTML=`<div class="tag"><b>${esc(a.frame)} inspection</b> · ${esc(a.subject)}</div>`+esc(rr.text||rr.error||'');}
  else if(a.kind==='synth'){$('#o_synth').checked=true;$('#q').value='what is '+a.subject;ask();}
  else if(a.kind==='summarize'){const ww=add('',`<span class="mut">summarizing ${esc(a.subject)}…</span>`);const rr=await post('/api/summarize',{subject:a.subject,question:q});ww.innerHTML=`<div class="tag"><b>summary</b> · ${esc(rr.subject||a.subject)} · ${rr.read} passages · ${esc(rr.scorer)} scorer</div>`+(rr.items||[]).map(it=>`<div>${esc(it.sentence)} <small class="mut">[${esc(it.title)} · ${it.score}: ${esc(it.why)}]</small></div>`).join('');}});
 w.querySelectorAll('.rd button').forEach(b=>b.onclick=async()=>{const body={kind:'parse',question:q,type:w.querySelector('.rd_t').value,subject:w.querySelector('.rd_s').value.trim(),attribute:w.querySelector('.rd_a').value.trim()};if(!body.type||!body.subject){alert('choose a type and give the subject');return;}const rr=await post('/api/feedback',body);b.textContent=rr.ok?`learned shape “${rr.template}” (bank: ${rr.bank.user} yours)`:(rr.reason||rr.error||'not accepted');b.disabled=!!rr.ok;});
 w.querySelectorAll('.fb button').forEach(b=>b.onclick=async()=>{const k=b.dataset.k;const body={kind:k,question:q,title:r.title,why:r.why};
  if(k==='pick'){body.title=w.querySelector('.fbt').value.trim();if(!body.title)return;}
  if(k==='fact'){body.text=w.querySelector('.fbf').value.trim();body.source=w.querySelector('.fbs').value.trim();body.project=w.querySelector('.fbp').value;if(!body.text)return;}
  let rr=await post('/api/feedback',body);const out=w.querySelector('.fbr');
  if(k==='fact'&&rr.ok===false&&rr.reasons&&rr.reasons.some(x=>x.includes('confirm'))&&confirm('Not supported by any indexed passage. Save it as a fact you state yourself (tier 3)?\n'+rr.reasons.join('\n'))){body.confirm=true;rr=await post('/api/feedback',body);}
  if(k==='fact'){const msg=rr.error?rr.error:((rr.page?(rr.page.error?'source: '+rr.page.error+' · ':`source page stored in Library: “${rr.page.title}” (${rr.page.words} words)${rr.page.remembered?' · this question will read it next time':''}${rr.page.project?' · project learned '+(rr.page.project.learned||[]).slice(0,5).join(', ')+' (+'+(rr.page.project.candidates||0)+' candidates)':''} · `):'')+(rr.ok?`learned (${rr.status}, tier ${rr.tier}${rr.superseded?', supersedes an older statement':''}) — chat shard: ${rr.shard&&rr.shard.facts} facts`:'not accepted: '+(rr.reasons||[]).join('; ')));add('',`<div class="tag"><b>teach</b></div>${esc(msg)}`);}
  out.textContent=rr.error?rr.error:(k==='fact'?((rr.page?(rr.page.error?'source: '+rr.page.error+' · ':`source page stored: “${rr.page.title}” (${rr.page.words} words) · `):'')+(rr.ok?`learned (${rr.status}, tier ${rr.tier}${rr.superseded?', supersedes an older statement':''}) — chat shard: ${rr.shard&&rr.shard.facts} facts`:'not accepted: '+(rr.reasons||[]).join('; '))):(k==='pick'?`will answer this question from “${body.title}”`+(rr.learned&&rr.learned.subject_rule?` — and “${rr.learned.subject_rule[0]}” now means it everywhere`:''):'noted'));});}
$('#send').onclick=ask;$('#q').onkeydown=e=>{if(e.key==='Enter')ask()};
$('#run').onclick=async()=>{const o=opts();$('#an_t').textContent='running…';
 const r=await (await fetch('/api/analyze',{method:'POST',body:JSON.stringify({text:$('#txt').value,components:o.components,upto:$('#o_upto').value})})).json();
 if(r.error){$('#an_t').textContent=r.error;return}$('#an_t').textContent=r.seconds+'s · '+r.trace.map(t=>t[0]+(String(t[1]).startsWith('skipped')?'(skipped)':'')).join(' → ');
 const card=(t,b)=>`<div class="card"><h3>${t}</h3>${b}</div>`;let h='';
 if(r.about)h+=card('About (context estimator)',r.about.map(a=>`<span class="pill on">${esc(a.entity)} <span class="mut">${a.score}</span></span>`).join(' '));
 if(r.direction)h+=card('Direction verifier',`reversals: ${r.direction.reversals.length} · negation conflicts: ${r.direction.negation_conflicts.length}`+(r.direction.reversals.length?'<br>'+r.direction.reversals.map(x=>esc(x.record)).join('<br>'):''));
 if(r.skeleton)h+=card('Skeleton',r.skeleton.records.map(x=>esc(x)).join('<br>'));
 if(r.records)h+=card(`Records (${r.records.length})`,`<table>${r.records.slice(0,80).map(x=>`<tr><td>${esc(x.actor)}</td><td>${esc(x.action)}</td><td>${esc(x.patient)}</td><td class="mut">${x.status==='asserted'?'':esc(x.status)}</td><td class="mut">s${x.sentence}</td></tr>`).join('')}</table>`);
 if(r.entities)h+=card(`Entities (${r.entities.length})`,r.entities.map(e=>`<span class="pill">${esc(e.label)} <span class="mut">${esc(e.kind)}</span></span>`).join(' '));
 if(r.tags)h+=card('Front end (first sentences)',r.tags.map(s=>s.map(([w,t])=>`${esc(w)}<sub class="mut">${esc(t)}</sub>`).join(' ')).join('<br><br>'));
 if(r.prose)h+=card('Writer',esc(r.prose));
 $('#an_out').innerHTML=h};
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
$('#gy_go').onclick=()=>gym('start');$('#gy_stop').onclick=()=>gym('stop');$('#gy_ref').onclick=()=>gym();document.querySelector('nav button[data-t=gym]').addEventListener('click',()=>gym());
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
    from .scan import _rev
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
