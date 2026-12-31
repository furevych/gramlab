"""Run the system on your own computer.

Data folder (default ~/gramlab-data, or $GRAMLAB_DATA):
    models/     frontend.pkl linker.pkl typer.pkl about.pkl      (gramlab-core / gramlab-corpus output)
    bm25/       weights.npz vocab.json titles.json offsets.npy meta.json passages.jsonl   (gramlab-fullwiki or gramlab output)
    wordnet/    WordNet 3.0 dict files (index.noun, data.noun, ...) — scripts/download_models.py fetches them
    dense/      q.npy scale.npy meta.json   (gramlab-dense-index output; optional, needs sentence-transformers)
    shards/     *.jsonl from gramlab-corpus (optional)

    python -m gramlab.system.local ask "what is gravity"
    python -m gramlab.system.local ask "who discovered penicillin" --writer Qwen/Qwen2.5-0.5B-Instruct
    python -m gramlab.system.local chat                    # interactive
    python -m gramlab.system.local read book.txt           # chapters -> structured summary + faithfulness
    python -m gramlab.system.local status                  # component board
Needs: numpy, scipy, scikit-learn. Writer (optional): torch, transformers.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def data_dir():
    return Path(os.environ.get("GRAMLAB_DATA", Path.home() / "gramlab-data"))


def load(models=True, index=True, writer=None):
    d = data_dir()
    if (d / "wordnet" / "index.noun").exists():
        os.environ.setdefault("WORDNET_DIR", str(d / "wordnet"))
    from .board import System
    from .chat import Chat
    system = System.default(str(d / "models")) if models and (d / "models" / "linker.pkl").exists() else None
    # a download that was cut short leaves shards inside the staging folder: adopt them (finance / IT were left there)
    for stray in list((d / "_dom").rglob("weights.npz")) if (d / "_dom").exists() else []:
        name = stray.parent.name
        if name.startswith("bm25_") and not (d / name / "weights.npz").exists():
            try:
                import shutil
                shutil.move(str(stray.parent), str(d / name)); print(f"adopted shard {name} from _dom", flush=True)
            except Exception as e:
                print(f"could not adopt {name}: {e}", flush=True)
    idx = None
    if index and (d / "bm25" / "weights.npz").exists():
        from ..retrieval import BM25Index
        idx = BM25Index.load(str(d / "bm25"))
        if (d / "dense" / "q.npy").exists():                      # BM25 candidates -> MiniLM rerank (run 26)
            try:
                from .dense import DenseIndex, Hybrid
                dense = DenseIndex.load(str(d / "dense"))
                if len(dense) == len(idx):
                    idx = Hybrid(idx, dense, n_candidates=200, weight=float(os.environ.get("GRAMLAB_DENSE_W", "0.8")))
                else:
                    print(f"note: dense index ({len(dense):,}) does not match BM25 ({len(idx):,}); using BM25 only", file=sys.stderr)
            except Exception as e:
                print(f"note: dense index not used ({type(e).__name__}: {e}); pip install sentence-transformers torch", file=sys.stderr)
    # domain shards with full article text (bm25_<name>/): medical first; searched beside the general index
    if idx is not None:
        from ..retrieval import BM25Index as _B, MultiIndex
        shards = []
        for sd in sorted(d.glob("bm25_*")):
            if sd.name.startswith("bm25_mod_") or (sd / "OFF").exists():      # OFF: switched off by the gatekeeper
                continue                                          # module shards are mounted below, by the registry (enabled / tier / weight)
            if (sd / "weights.npz").exists():
                try:
                    shards.append((sd.name[5:], _B.load(str(sd)), 1.3 if sd.name == "bm25_user" else (1.1 if sd.name == "bm25_chat" else 1.15)))
                except Exception as e:
                    print(f"note: shard {sd.name} not loaded ({type(e).__name__}: {e})", file=sys.stderr)
        # shards that get swapped while the app runs (user, chat, modules) go last, so the leading shards' passage
        # ids never move and the title map can be refreshed for the tail alone (chat.refresh_titles)
        shards = [s for s in shards if s[0] not in ("user", "chat")] + [s for s in shards if s[0] in ("user", "chat")]
        tiers = {"general": 2, "med": 2, "chemfood": 2, "finance": 2, "it": 2, "user": 1, "chat": 3, **{n: 2 for n, _, _ in shards if n.startswith("deep-")}}
        try:
            from .modules import enabled_shards
            for name, path, weight, tier, domain in enabled_shards(d):
                try:
                    shards.append((f"mod:{name}", _B.load(path), weight)); tiers[f"mod:{name}"] = tier
                except Exception as e:
                    print(f"note: module shard {name} not loaded ({type(e).__name__}: {e})", file=sys.stderr)
        except Exception:
            pass
        if shards:
            idx = MultiIndex([("general", idx, 1.0)] + shards, tiers=tiers)
    wn = None
    try:
        from ..core.wordnet import WordNet
        wn = WordNet()
    except Exception:
        pass
    gen = None
    if writer:
        from .reader import hf_generator
        gen = hf_generator(writer, max_new_tokens=120)
    chat = Chat(index=idx, system=system, generate=gen, wordnet=wn)
    chat.data_dir = d
    chat.models_dir = d / "models"
    try:
        from .learn import QueryMemory
        chat.memory = QueryMemory(d)                              # learned relevance (chat corrections), see learn.py
    except Exception:
        chat.memory = None
    return chat, system


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gramlab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask"); a.add_argument("question", nargs="+"); a.add_argument("--writer", default=None)
    c = sub.add_parser("chat"); c.add_argument("--writer", default=None)
    r = sub.add_parser("read"); r.add_argument("path"); r.add_argument("--writer", default=None); r.add_argument("--chapters", type=int, default=None)
    sub.add_parser("status")
    ad = sub.add_parser("add", help="add your own material to the personal shard (no retraining needed)")
    ad.add_argument("--title", default=None); ad.add_argument("--file", default=None); ad.add_argument("--wiki", action="store_true", help="fetch the Wikipedia article titled --title")
    ad.add_argument("--url", default=None, help="a Wikipedia URL")
    fg = sub.add_parser("forget", help="remove a document from the personal shard"); fg.add_argument("--title", required=True)
    sub.add_parser("library", help="list the documents in the personal shard")
    te = sub.add_parser("teach", help="state one fact; it enters the chat shard if it passes the gate (learn.py)")
    te.add_argument("text", nargs="+"); te.add_argument("--subject", default=""); te.add_argument("--source", default=""); te.add_argument("--confirm", action="store_true")
    pk = sub.add_parser("pick", help="teach relevance: this question should be answered from this article"); pk.add_argument("question"); pk.add_argument("title")
    sub.add_parser("learned", help="what has been learned from chat: facts, query memory, feedback tail")
    se = sub.add_parser("series", help="dated numbers for subjects (chart data): local series \"Nvidia, AMD\" --metric revenue")
    se.add_argument("subjects"); se.add_argument("--metric", default=""); se.add_argument("--json", action="store_true")
    mo = sub.add_parser("modules", help="external data modules: scan <path> | list | set <name> [--enabled 0/1 --tier N --weight W --domain D --chunk_words N] | build <name> | remove <name>")
    mo.add_argument("action", choices=["scan", "list", "set", "build", "remove"]); mo.add_argument("target", nargs="?")
    mo.add_argument("--enabled", default=None); mo.add_argument("--tier", default=None); mo.add_argument("--weight", default=None)
    mo.add_argument("--domain", default=None); mo.add_argument("--chunk_words", default=None); mo.add_argument("--date", default=None); mo.add_argument("--notes", default=None)
    e = sub.add_parser("eval", help="fixed end-to-end question set: title hit and answer hit"); e.add_argument("--file", default=None); e.add_argument("--writer", default=None)
    args = ap.parse_args(argv)

    if args.cmd == "series":
        from . import series
        chat, _ = load(models=False)
        rows = series.collect(chat, [x for x in args.subjects.split(",")], args.metric)
        print(json.dumps(rows, ensure_ascii=False, indent=1) if args.json else series.table(rows)); return
    if args.cmd in ("teach", "pick", "learned"):
        from . import learn
        d = data_dir()
        if args.cmd == "teach":
            chat, _ = load(models=False)
            j = learn.teach(d, " ".join(args.text), args.subject, args.source, args.confirm, index=chat.index)
            print(json.dumps(j, ensure_ascii=False, indent=1)); return
        if args.cmd == "pick":
            from .questions import understand
            print(learn.QueryMemory(d).remember(args.question, args.title, understand(args.question).subject or "")); return
        qm = learn.QueryMemory(d)
        print(json.dumps({"facts": learn.read_facts(d), "queries": qm.data["queries"], "subjects": qm.data["subjects"], "feedback": learn.read_log(d, 20)}, ensure_ascii=False, indent=1)); return
    if args.cmd == "modules":
        from . import modules as mod
        d = data_dir()
        if args.action == "scan":
            found = mod.scan(d, args.target or ".")
            for r in found:
                print(f"  {r['name']}: {r['documents']} documents at {r['path']} (domain {r['domain']}, tier {r['tier']}, weight {r['weight']})")
                print("   ", mod.build(d, r["name"]))
        elif args.action == "list":
            for name, r in mod.load_registry(d).items():
                print(f"  {'on ' if r.get('enabled', True) else 'off'} {name}: {r.get('documents', 0)} docs, {r.get('passages', 0)} passages, domain {r.get('domain')}, tier {r.get('tier')}, weight {r.get('weight')}, built {r.get('built') or '-'}, {r.get('path')}")
        elif args.action == "set":
            print(mod.set_options(d, args.target, enabled=args.enabled, tier=args.tier, weight=args.weight, domain=args.domain, chunk_words=args.chunk_words, date=args.date, notes=args.notes))
        elif args.action == "build":
            print(mod.build(d, args.target))
        elif args.action == "remove":
            print(mod.remove(d, args.target))
        return
    if args.cmd in ("add", "forget", "library"):
        from . import library as lib
        d = data_dir()
        if args.cmd == "library":
            for r in lib.read_docs(d):
                print(f"  {r['title']}  ({r['words']} words, {r['added']}, {r.get('source') or 'pasted'})")
            return
        if args.cmd == "forget":
            print(lib.forget(d, args.title)); return
        if args.url or args.wiki:
            title, text, src = lib.fetch_url(args.url or args.title) if (args.url or '').startswith('http') else lib.fetch_wikipedia(args.title or args.url)
        elif args.file:
            title = args.title or Path(args.file).stem
            text = Path(args.file).read_text(encoding="utf-8", errors="replace"); src = str(Path(args.file).resolve())
        else:
            sys.exit("give --file, --wiki (with --title) or --url")
        print(f"adding '{title}' ({len(text.split())} words) from {src}")
        print(lib.add_document(d, title, text, src))
        return
    if args.cmd == "eval":
        import re
        from ..retrieval import clean_title
        chat, _ = load(writer=args.writer)
        path = Path(args.file) if args.file else Path(__file__).with_name("eval_questions.jsonl")
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        th = ah = n = 0; miss = []
        for r in rows:
            a = chat.ask(r["q"]); n += 1
            t_ok = (not r["title"]) or clean_title(a.title or "").lower() == r["title"].lower()
            a_ok = any(x.lower() in (a.text or "").lower() for x in r["answer"] if x) or not any(r["answer"])
            th += t_ok; ah += a_ok
            if not (t_ok and a_ok):
                miss.append(f"  {r['q']!r}: read {a.title!r} ({a.why}) -> {a.text[:70]!r}")
        print(f"{n} questions · article right {th}/{n} ({th / n:.2f}) · answer contains expected {ah}/{n} ({ah / n:.2f})")
        print("\n".join(miss))
        return

    if args.cmd == "status":
        _, system = load(index=False)
        print(system.status() if system else f"no models in {data_dir() / 'models'} — run scripts/download_models.py")
        return
    if args.cmd == "read":
        from .reader import Reader, hf_generator
        gen = hf_generator(args.writer, max_new_tokens=180) if args.writer else None
        R = Reader(str(data_dir() / "models"), generate=gen)
        out = R.read_book(Path(args.path).read_text(encoding="utf-8", errors="ignore"), max_chapters=args.chapters)
        print("book about:", out["book"]["about"]); print("faithfulness:", out["faithfulness_total"])
        for ch in out["chapters"]:
            print(f"\n== {ch['id']} about {ch['about'][:5]}\n{ch['summary']}")
        Path(args.path).with_suffix(".gramlab.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        return
    chat, system = load(writer=args.writer)
    if chat.index is None:
        print(f"note: no BM25 index in {data_dir() / 'bm25'} — only exact local answers work", file=sys.stderr)
    if args.cmd == "ask":
        print(chat.ask(" ".join(args.question)))
        return
    print("gramlab chat — empty line to quit")
    while True:
        try:
            q = input("you> ").strip()
        except EOFError:
            break
        if not q:
            break
        print("model>", chat.ask(q), "\n")


if __name__ == "__main__":
    main()
