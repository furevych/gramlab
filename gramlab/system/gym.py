"""The gym: a permanent loop that asks the system real questions, grades the answers against known ones, sorts every
failure by its CAUSE, and turns failures into material that improves the system.

One pass per code version:
    measure   dialogue set + 400 held-out questions (never learned from) → one score line per version
    train     10,000 questions; each failure becomes one of
                crash          the code raised                             → fix the rule
                right_article  the article was right, the sentence was not → sentence picker
                wrong_article  another passage in the index has the answer → a training pair (question, good, bad)
                no_data        nothing in the index has it                 → material to collect
Questions you add (import) are asked first. Grading is by string match with the known answer, so it needs no other AI;
it is strict (a right answer worded differently counts as wrong) and slightly lucky on very short answers.

Files, in <data>/user/gym/: state.json, results.jsonl, pairs.jsonl, extra.jsonl, scores.jsonl
"""
import json, re, threading, time
from collections import Counter
from pathlib import Path

SETS = Path(__file__).resolve().parent / "data" / "gym"
ASK = {"mode": "passage", "learned": False, "enrich": False, "evidence": False, "writer": False, "remember": False, "live": False}


def norm(s):
    s = re.sub(r"[^\w\s]", " ", str(s).lower().replace(",", ""))
    return " " + re.sub(r"\s+", " ", re.sub(r"\b(?:a|an|the)\b", " ", s)).strip() + " "


def has_answer(text, answers):
    t = norm(text)
    return any(norm(a).strip() and norm(a) in t for a in answers)


def read(p):
    if not Path(p).exists():
        return []
    out = []
    for l in open(p, encoding="utf-8"):
        try:
            out.append(json.loads(l))
        except ValueError:
            pass                                           # a line cut by a power loss is skipped
    return out


class Tail:
    """Follows a growing file: every line is read once, not the whole file at every look (with 100,000 results the status took 5 to 30 seconds and held up the chat)."""
    def __init__(self, path, keep=None): self.path, self.keep, self.at, self.n, self.rows, self.lock = Path(path), keep, 0, 0, [], threading.Lock()

    def look(self):
        with self.lock:
            size = self.path.stat().st_size if self.path.exists() else 0
            if size < self.at: self.at, self.n, self.rows = 0, 0, []                    # a new, shorter file
            if size > self.at:
                with open(self.path, "rb") as f:
                    f.seek(self.at)
                    for l in f:
                        if not l.endswith(b"\n"): break                                # still being written
                        self.at += len(l); self.n += 1
                        if self.keep:
                            try: r = self.keep(json.loads(l))
                            except ValueError: continue
                            if r is not None: self.rows.append(r)
            return self


class Gym(threading.Thread):
    HOLDOUT_EVERY = 2500          # questions between two measurements of the same version

    def __init__(self, data, get_chat, ask_lock, rev="", user_idle=lambda: True, board=None):
        super().__init__(daemon=True, name="gym")
        self.dir = Path(data) / "user" / "gym"; self.dir.mkdir(parents=True, exist_ok=True)
        self.get_chat, self.ask_lock, self.rev, self.user_idle = get_chat, ask_lock, rev, user_idle
        self.state = {"on": False, "cursor": 0, "passes": 0, "phase": "idle"}
        try:
            self.state.update(json.loads((self.dir / "state.json").read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
        self.train = read(SETS / "train.jsonl"); self.hold = read(SETS / "holdout.jsonl"); self.talk = read(SETS / "dialogue.jsonl"); self.science = read(SETS / "science.jsonl")
        self.error = ""; self.board = board; self.library = ""; self.reading = ""; self.picker = ""; self.ready = 0            # ready: when the asked-for articles last became searchable

    # ---- files
    def save(self):
        tmp = self.dir / "state.tmp"
        tmp.write_text(json.dumps(self.state), encoding="utf-8")
        for _ in range(5):
            try:
                tmp.replace(self.dir / "state.json"); return
            except OSError:
                time.sleep(0.2)                              # Windows: a virus scanner can hold the file for a moment

    def append(self, name, row):
        with open(self.dir / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ---- one question
    def grade(self, chat, item, diagnose=True, live=False):
        q, ans = item["question"], item["answer"]
        t0 = time.time()
        try:
            a = chat.ask(q, **{**ASK, "live": live})
        except Exception as e:
            return {"grade": "crash", "note": f"{type(e).__name__}: {e}"[:160], "title": "", "text": "", "sec": round(time.time() - t0, 2)}
        row = {"title": str(a.title), "text": a.text[:240], "why": str(a.why)[:160], "sec": round(time.time() - t0, 2)}
        row["unsure"] = a.kind == "none" or str(a.why).startswith("weak fit")
        if has_answer(a.text, ans):
            return {**row, "grade": "right"}
        if not diagnose:
            return {**row, "grade": "wrong"}
        from .dialogue import missing_words, content
        if a.title and any(has_answer(p, ans) for p in self.texts(chat, str(a.title))):
            return {**row, "grade": "right_article"}
        need = len(content(q))
        for _s, j in chat.index.search(q, k=40):
            p = chat.index.passage(j)
            if has_answer(p["text"], ans) and len(missing_words(q, f"{p.get('title', '')} {p['text']}")) <= need * 0.4:
                return {**row, "grade": "wrong_article", "good_title": str(p.get("title", "")), "good_text": p["text"][:900]}
        return {**row, "grade": "no_data"}

    @staticmethod
    def texts(chat, title):
        try:
            return [p["text"] if isinstance(p, dict) else str(p) for p in chat.article_passages(title)]
        except Exception:
            return []

    # ---- phases
    def wait_turn(self):
        while self.state["on"] and not self.user_idle():
            time.sleep(1)                                    # you are chatting: the gym steps aside
        return self.state["on"]

    def lib(self):
        """what is under examination besides the code: the library that is mounted and how widely is read"""
        return " + ".join(x for x in (self.library, self.reading, self.picker) if x)

    def measure(self, live=False, science=False):
        """live=True: the same exam while whole Wikipedia articles may be read (a separate line in the scores)."""
        items = self.science if science else self.hold              # science: 100 other questions, offline, a line of their own
        self.state["phase"] = "measure science" if science else "measure online" if live else "measure"
        chat = self.get_chat(); library = self.lib(); t0 = time.time(); talk_bad, c, unsure_wrong = [], Counter(), 0
        by, marks = {}, ""
        for it in self.talk if not live and not science else []:
            if not self.wait_turn():
                return
            with self.ask_lock:
                turn, chat.turn = getattr(chat, "turn", None), None       # scored without your conversation, which is put back
                try:
                    got = chat.ask(it["question"], **ASK).qtype
                except Exception as e:
                    got = f"crash {type(e).__name__}"
                finally:
                    chat.turn = turn
            if got != it["expect"]:
                talk_bad.append([it["question"], got, it["expect"]])
        for i, it in enumerate(items):
            if not self.wait_turn():
                return
            with self.ask_lock:
                r = self.grade(chat, it, diagnose=False, live=live)
            if r["grade"] == "crash":
                self.state["error"] = f"{time.strftime('%H:%M:%S')} test question “{it['question'][:60]}”: {r.get('note', '')}"[:200]
            c[r["grade"]] += 1; by.setdefault(it["topic"], Counter())[r["grade"]] += 1
            unsure_wrong += r["grade"] != "right" and bool(r.get("unsure")); marks += "1" if r["grade"] == "right" else "0"
            self.state["measured"] = i + 1
            time.sleep(0.05)
        n = max(1, len(items)); wrong = n - c["right"]
        row = {"when": time.strftime("%Y-%m-%d %H:%M"), "rev": self.rev, "mode": "science" if science else "online" if live else "offline", "n": n, "right": round(c["right"] / n, 3), "crash": c["crash"],
               "admits_unsure_when_wrong": round(unsure_wrong / max(1, wrong), 3), "confidently_wrong": round((wrong - unsure_wrong) / n, 3),
               "topics": {t: round(k["right"] / max(1, sum(k.values())), 3) for t, k in by.items()},
               "dialogue": round(1 - len(talk_bad) / max(1, len(self.talk)), 3), "dialogue_misses": talk_bad[:12], "library": library, "marks": marks, "sec": round((time.time() - t0) / max(1, len(marks)), 2)}
        if library != self.lib(): return                         # another library came during the exam: this one counts for nothing
        lv = getattr(chat, "live", None)
        if live and lv is not None and lv.status()["waiting"]:
            row["note"] = "Wikipedia did not answer for a part of the exam"
        self.append("scores.jsonl", row)
        if not science and (live or lv is None) and self.science:
            self.measure(science=True)
        elif science or live or lv is None:
            self.state["measured_rev"] = f"{self.rev} {self.lib()}".strip(); self.state["since"] = 0; self.save()
        else:
            self.measure(live=True)

    def next_item(self):
        if self.board is not None and self.ready and self.state.get("since", 0) % 2:      # every second question: one that waited for an article, once the index holds it
            t = self.board.take(("ask again",), 1, before=self.ready)
            if t:
                x = t[0]["detail"][0]; return {"id": x.get("id", ""), "question": x["question"], "answer": x["answer"], "topic": x.get("topic", "yours"), "_task": t[0]}
        extra = read(self.dir / "extra.jsonl"); k = self.state.get("extra_cursor", 0)
        if k < len(extra):
            self.state["extra_cursor"] = k + 1
            return extra[k]
        if self.state["cursor"] >= len(self.train):
            self.state["cursor"] = 0; self.state["passes"] += 1
        it = self.train[self.state["cursor"]]; self.state["cursor"] += 1
        return it

    def step(self):
        self.state["phase"] = "train"
        chat = self.get_chat(); it = self.next_item()
        with self.ask_lock:
            r = self.grade(chat, it)
        row = {"id": it.get("id", ""), "rev": self.rev, "question": it["question"], "answer": it["answer"][:4], "topic": it.get("topic", "yours"), **{k: v for k, v in r.items() if k != "good_text"}}
        self.append("results.jsonl", row)
        if r["grade"] == "wrong_article":
            self.append("pairs.jsonl", {"question": it["question"], "answer": it["answer"][:4], "good": {"title": r["good_title"], "text": r["good_text"]}, "bad": {"title": r["title"], "text": r["text"]}, "rev": self.rev})
        if self.board is not None:
            from . import workboard as wb
            if it.get("_task"):                                  # asked again after the collector brought an article
                self.board.finish(it["_task"], "right" if r["grade"] == "right" else r["grade"])
            else:
                wb.from_grade(self.board, it, r)
        self.state["since"] = self.state.get("since", 0) + 1
        if self.state["since"] % 10 == 0 or str(it.get("id", "")).startswith("x"):
            self.save()

    # ---- export: training data for the article picker
    def export_items(self):
        return [("train", it) for it in self.train] + [("holdout", it) for it in self.hold]

    def export_step(self, n=20):
        """One question → its real top-20 search results with labels, all cut the same way (so length or wording of the
        app cannot give the label away). good: contains the known answer and covers the question; a passage with the
        answer but little of the question is left out as doubtful. Questions without both kinds are only counted."""
        from .dialogue import missing_words, content
        st = self.state["export"]; items = self.export_items()
        if st["cursor"] >= len(items):
            st["on"] = False; st["done"] = True; self.save(); return
        split, it = items[st["cursor"]]; st["cursor"] += 1
        chat = self.get_chat(); q, ans = it["question"], it["answer"]
        with self.ask_lock:
            ps = [(sc, chat.index.passage(j)) for sc, j in chat.index.search(q, k=2 * n)]
        need, cands, seen = max(1, len(content(q))), [], set()
        for sc, p in ps:
            text = re.sub(r"\s+", " ", p["text"]).strip()[:700]; title = str(p.get("title", ""))
            if (title, text[:120]) in seen:
                continue
            seen.add((title, text[:120]))
            label = 0
            if has_answer(text, ans):
                if len(missing_words(q, f"{title} {text}")) > need * 0.4:
                    continue
                label = 1
            cands.append({"title": title, "text": text, "label": label, "bm25": round(float(sc), 3)})
            if len(cands) == n:
                break
        st[split] = st.get(split, 0) + 1
        if any(c["label"] for c in cands) and not all(c["label"] for c in cands):
            st[split + "_kept"] = st.get(split + "_kept", 0) + 1
            self.append("candidates.jsonl", {"id": it["id"], "split": split, "topic": it["topic"], "question": q, "answer": it["answer"][:6], "candidates": cands})
        if st["cursor"] % 25 == 0:
            self.save()

    def start_export(self):
        st = self.state.setdefault("export", {"cursor": 0})
        if st.get("done"):
            self.state["export"] = st = {"cursor": 0}
            (self.dir / "candidates.jsonl").unlink(missing_ok=True)
        st["on"] = True; self.save()

    def run(self):
        while True:
            try:
                if not self.state["on"] or self.get_chat() is None:
                    self.state["phase"] = "idle"; time.sleep(2); continue
                if (self.state.get("export") or {}).get("on"):    # first the export, then the usual questions
                    self.state["phase"] = "export"
                    if self.wait_turn():
                        self.export_step(); time.sleep(0.02)
                    continue
                if (self.state.get("pools") or {}).get("on"):     # wide pools for the comparison of pickers and readers (pools.py)
                    self.state["phase"] = "pools"
                    if self.wait_turn():
                        from . import pools
                        st = self.state["pools"]
                        if not pools.step(self, st):
                            st["on"] = False; self.save(); st["said"] = pools.upload(self); self.save()
                        elif st["cursor"] % 10 == 0: self.save()
                    continue
                if self.state.get("measured_rev") != f"{self.rev} {self.lib()}".strip():
                    self.measure(); continue
                if self.wait_turn():
                    self.step(); time.sleep(0.1)
                    if self.state.get("since", 0) >= self.HOLDOUT_EVERY:
                        self.measure()
            except Exception as e:                           # the loop never dies; the reason is shown in the status
                self.error = f"{time.strftime('%H:%M:%S')} {type(e).__name__}: {e}"[:200]; time.sleep(5)

    # ---- control
    def switch(self, on):
        self.state["on"] = bool(on); self.save()

    def add(self, items):
        ok = 0
        for it in items:
            q = str(it.get("question", "")).strip(); a = it.get("answer") or it.get("answers") or []
            a = [a] if isinstance(a, str) else [str(x) for x in a]
            a = [x.strip() for x in a if x and x.strip()]
            if q and a:
                self.append("extra.jsonl", {"id": f"x{int(time.time())}-{ok}", "question": q[:400], "answer": a, "topic": it.get("topic", "yours")}); ok += 1
        return ok

    def status(self, examples=6):
        if not hasattr(self, "_tails"):
            slim = ("question", "answer", "title", "good_title", "note", "text", "grade", "topic", "sec")
            self._tails = {"results": Tail(self.dir / "results.jsonl", lambda r: {k: r[k] for k in slim if k in r} if r.get("rev") == self.rev else None), "pairs": Tail(self.dir / "pairs.jsonl"), "extra": Tail(self.dir / "extra.jsonl")}
        rows = list(self._tails["results"].look().rows)
        c = Counter(r["grade"] for r in rows); n = max(1, len(rows)); ex = {}
        for r in reversed(rows):
            e = ex.setdefault(r["grade"], [])
            if r["grade"] != "right" and len(e) < examples:
                e.append({k: r.get(k) for k in ("question", "answer", "title", "good_title", "note", "text")})
        ex.pop("right", None)
        by = {}
        for r in rows:
            by.setdefault(r["topic"], Counter())[r["grade"]] += 1
        return {"on": self.state["on"], "phase": self.state["phase"], "export": self.state.get("export"), "pools": self.state.get("pools"), "picker": self.state.get("picker"), "label": self.lib(), "measured": self.state.get("measured", 0), "holdout_size": len(self.hold), "rev": self.rev, "cursor": self.state["cursor"], "total": len(self.train), "passes": self.state["passes"],
                "asked": len(rows), "grades": dict(c), "share": {k: round(v / n, 3) for k, v in c.items()}, "topics": {t: dict(k) for t, k in by.items()},
                "sec_per_question": round(sum(r.get("sec", 0) for r in rows) / n, 2), "pairs": self._tails["pairs"].look().n, "extra": self._tails["extra"].look().n,
                "scores": [{k: v for k, v in r.items() if k != "marks"} for r in read(self.dir / "scores.jsonl")[-12:]], "examples": ex, "error": self.error}
