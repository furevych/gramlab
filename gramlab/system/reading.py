"""How widely the answer is looked for (docs/PICKER.md): the same small picker and reader, but more passages to choose from.

usual   20 passages of the search, the 6-8 closest passages of two or three articles
wide    100 passages of the search, 12 passages of three articles, and a large library (bm25_deep-*, made on Kaggle) that is asked SEPARATELY, 50 passages:
        mixed into the main search it only pushed other passages out (exam 2026-12-31: 19 won, 19 lost)
The setting lives in <data>/board/reading.json; the exam decides whether it stays."""
import json
from pathlib import Path

WIDE = {"search": 100, "article": 12, "articles": 3, "library": 50, "read": 20, "choose": 0}          # choose 1: the answer is weighed (choose.py); read: how many of them, the picker's best, the reader marks (10 cost nothing on the practice pools)
SURE = 14.5          # the best of 150 passages scores higher than the best of 24 even when it is wrong: on the practice pools 14.5 gives as many sure mistakes (13.0%) as 12.2 did before


def file(d): return Path(d) / "board" / "reading.json"


def load(d):
    try: c = json.loads(file(d).read_text(encoding="utf-8"))
    except (OSError, ValueError): return None
    return {k: max(0, min(300, int(c.get(k, v)))) for k, v in WIDE.items()} | {"sure": float(c.get("sure", SURE))} if isinstance(c, dict) and c else None


def save(d, cfg):
    f = file(d); f.parent.mkdir(exist_ok=True); f.write_text(json.dumps(cfg or {}), encoding="utf-8")


def label(cfg): return f"wide {cfg['search']}-{cfg['article']}x{cfg['articles']}-{cfg['library']} read {cfg['read']} sure {cfg['sure']:g}" + (" weighed" if cfg.get("choose") else "") if cfg else ""


def attach(chat, d):
    """put the setting, and the library it asks for, on the chat; -> its label for the exam"""
    cfg = load(d); chat.library = getattr(chat, "library", None) if cfg and cfg["library"] else None
    if cfg and cfg["library"] and chat.library is None:
        from ..retrieval import BM25Index
        F = sorted(p for p in Path(d).glob("bm25_deep-*") if (p / "weights.npz").exists() and (p / "OFF").exists())          # one that is switched on is in the main search already
        if F: chat.library = BM25Index.load(str(F[-1]))
    rd = getattr(chat, "span_reader", None)
    if rd is not None:
        if not hasattr(rd, "usual_sure"): rd.usual_sure = rd.sure
        rd.sure = cfg["sure"] if cfg else rd.usual_sure
        if cfg and cfg.get("choose"): rd.sure_chosen = cfg["sure"]               # the weighed answer has its own scale
    chat.reading = cfg; return label(cfg)


def from_library(ix, title, limit=400):
    """the passages of one article of the separate library"""
    from ..retrieval import clean_title, section_base
    out = [ix.passage(i) for i in list(ix.title_matches(clean_title(title)))[:limit]]; return [x for x in out if section_base(str(x.get("title", ""))) == title]
