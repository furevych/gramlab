"""Knowledge in: biographies and scientific articles into the system's layers, as shards other runs can attach.

Sources (all open, all reachable from Kaggle):
  arxiv    Cornell arXiv metadata (Kaggle dataset `Cornell-University/arxiv`): title + abstract + categories, 2.4M
  pubmed   NCBI PubMed baseline XML (ftp.ncbi.nlm.nih.gov/pubmed/baseline/pubmed26n0001.xml.gz …): title + abstract + MeSH
  wikibio  Hugging Face `wiki_bio`: first paragraphs of 728k Wikipedia biographies + infobox fields
  leads    our own full-Wikipedia lead passages (gramlab-fullwiki output), filtered to biographies by a lead-sentence test

For each document: sentences → events → entities → records → about. Written as JSONL shards:
  {id, source, title, about:[...], records:[[actor, action, patient, status, sent]], n_sents, n_records, meta}
plus a key-index shard (records with their keys) for the verifier. Everything else — the raw text — stays in its source.

    from gramlab.system.corpus import Ingester
    ing = Ingester(models_dir)
    stats = ing.run(iter_arxiv(path, max_docs=20000), out_path="shards/arxiv.jsonl")
"""
from __future__ import annotations

import gzip
import json
import re
import time
from collections import Counter
from pathlib import Path

from .board import System


# ------------------------------------------------------------------------------------------------ sources
def iter_arxiv(path, max_docs=None, categories=None):
    """Cornell arXiv metadata snapshot (one JSON per line)."""
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if categories and not any(c in d.get("categories", "") for c in categories):
                continue
            abstract = re.sub(r"\s+", " ", d.get("abstract", "")).strip()
            if len(abstract) < 200:
                continue
            yield {"id": "arxiv:" + d["id"], "source": "arxiv", "title": re.sub(r"\s+", " ", d.get("title", "")).strip(),
                   "text": abstract, "meta": {"categories": d.get("categories"), "year": (d.get("update_date") or "")[:4]}}
            n += 1
            if max_docs and n >= max_docs:
                return


def iter_pubmed(path, max_docs=None):
    """A PubMed baseline/update XML (.xml or .xml.gz): title + abstract text + MeSH headings."""
    import xml.etree.ElementTree as ET
    opener = gzip.open if str(path).endswith(".gz") else open
    n = 0
    with opener(path, "rb") as f:
        for _, el in ET.iterparse(f, events=("end",)):
            if el.tag != "PubmedArticle":
                continue
            pmid = el.findtext(".//PMID") or ""
            title = "".join(el.find(".//ArticleTitle").itertext()) if el.find(".//ArticleTitle") is not None else ""
            abst = " ".join("".join(a.itertext()) for a in el.findall(".//Abstract/AbstractText"))
            mesh = [m.findtext("DescriptorName") for m in el.findall(".//MeshHeading")]
            year = el.findtext(".//PubDate/Year") or ""
            el.clear()
            if len(abst) < 200:
                continue
            yield {"id": "pmid:" + pmid, "source": "pubmed", "title": title.strip(), "text": abst.strip(), "meta": {"mesh": mesh[:15], "year": year}}
            n += 1
            if max_docs and n >= max_docs:
                return


WIKIBIO_PARQUET = "https://huggingface.co/datasets/wiki_bio/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"


MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"}
LOWER_FIELDS = {"position", "occupation", "years", "caps", "goals", "height", "weight", "number", "genre", "instrument", "profession",
                "known_for", "fields", "title", "rank", "sport", "role", "religion", "currentclub"}
DETOK = [(" -lrb- ", " ("), ("-lrb- ", "("), (" -rrb-", ")"), (" -lsb- ", " ["), (" -rsb-", "]"), (" ,", ","), (" .", "."), (" ;", ";"),
         (" :", ":"), (" 's", "'s"), (" n't", "n't"), (" ''", '"'), ("`` ", '"'), (" ?", "?"), (" !", "!"), ("( ", "("), (" )", ")")]


def truecase_wikibio(text, box, title=""):
    """wiki_bio text is lowercased and tokenised ("walter extra is a german ... -lrb- born 1954 -rrb- ."): restore
    parentheses and spacing, capitalise sentence starts, and capitalise every token that the infobox or the title
    spells as a proper noun (names, places, clubs) — the tagger and the name detector both run on capitals."""
    proper = set()
    for k, v in box.items():
        if k in LOWER_FIELDS or not isinstance(v, str):
            continue
        for w in re.findall(r"[a-z][a-z'\-]+", v):
            if len(w) > 1:
                proper.add(w)
    for w in re.findall(r"[a-z][a-z'\-]+", title):
        proper.add(w)
    proper -= {"the", "of", "and", "in", "at", "de", "da", "van", "von", "for", "on", "to", "a", "an", "del", "la", "le", "du", "di"}
    out = []
    start = True
    for tok in text.split():
        low = tok.lower()
        if low in ("-lrb-", "-rrb-", "-lsb-", "-rsb-") or not low[0].isalpha():
            out.append(tok); start = start or low in ".!?"; continue
        if start or low in proper or low in MONTHS or low == "i":
            tok = tok[0].upper() + tok[1:]
        out.append(tok)
        start = low.endswith((".", "!", "?"))
        if low in ".!?":
            start = True
    s = " ".join(out)
    for a, b in DETOK:
        s = s.replace(a, b)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), s)
    return s


def iter_wikibio(path_or_url=WIKIBIO_PARQUET, max_docs=None):
    """Hugging Face wiki_bio, parquet export (the dataset script is no longer supported): target_text = first
    paragraph(s); input_text.table = infobox."""
    import pandas as pd
    df = pd.read_parquet(path_or_url)
    n = 0
    for _, d in df.iterrows():
        text = str(d["target_text"]).strip()
        if len(text) < 200:
            continue
        box = d["input_text"]["table"] if isinstance(d["input_text"], dict) else {}
        headers = list(box.get("column_header", [])); content = list(box.get("content", []))
        name = next((v for k, v in zip(headers, content) if k == "name"), "")
        ctx = str(d["input_text"].get("context", "")).strip() if isinstance(d["input_text"], dict) else ""
        title = str(name).strip() or ctx
        title = " ".join(w[:1].upper() + w[1:] for w in title.split())
        text = truecase_wikibio(text, dict(zip(headers, content)), title)
        yield {"id": f"wikibio:{n}", "source": "wikibio", "title": title, "text": text, "meta": {"infobox": dict(zip(headers[:12], content[:12]))}}
        n += 1
        if max_docs and n >= max_docs:
            return


BIO_LEAD = re.compile(r"\((?:born|\d{3,4}\s*[–-]|\d{1,2} \w+ \d{3,4})|\bwas an? [A-Za-z\- ]*(?:actor|actress|writer|poet|politician|player|singer|scientist|physicist|chemist|biologist|engineer|composer|painter|footballer|author|novelist|philosopher|historian|economist|physician|surgeon|general|bishop|king|queen|emperor)\b")


def iter_leads(passages_jsonl, max_docs=None, biographies_only=True):
    """Our own Wikipedia lead passages (gramlab-fullwiki output); a cheap lead-sentence test selects biographies."""
    n = 0
    with open(passages_jsonl, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            text = d.get("text") or d.get("passage") or ""
            if len(text) < 200 or (biographies_only and not BIO_LEAD.search(text[:300])):
                continue
            yield {"id": "wiki:" + str(d.get("title", n)), "source": "leads", "title": d.get("title", ""), "text": text, "meta": {}}
            n += 1
            if max_docs and n >= max_docs:
                return


# ------------------------------------------------------------------------------------------------ ingest
class Ingester:
    def __init__(self, models_dir="results"):
        self.system = System.default(models_dir)

    def run(self, docs, out_path, log=print, every=500):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time(); c = Counter(); verbs = Counter(); n = 0
        with open(out_path, "w", encoding="utf-8") as out:
            for d in docs:
                try:
                    doc = self.system.run(d["text"], d["id"], upto="context")
                except Exception as e:                       # one bad document never stops a shard
                    c["errors"] += 1; continue
                an = doc.layers["analysis"]; lab = an.reg.label
                recs = [[lab[a], v, lab[p], st, si] for a, v, p, st, si in an.records]
                for r in recs:
                    verbs[r[1]] += 1
                about = [a[0] for a in doc.layers["about"][:6]]
                row = {"id": d["id"], "source": d["source"], "title": d["title"], "about": about, "records": recs,
                       "n_sents": len(doc.layers["sentences"]), "n_records": len(recs), "meta": d.get("meta", {})}
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1; c["sents"] += row["n_sents"]; c["records"] += len(recs)
                # does the document's own title name its top entity? (the run-23 aboutness check, free on every corpus)
                tt = {w.lower() for w in re.findall(r"[A-Za-z]+", d["title"]) if len(w) > 2}
                if about and any(t.lower() in tt for t in re.findall(r"[A-Za-z]+", about[0]) if len(t) > 2):
                    c["about_hits_title"] += 1
                if n % every == 0:
                    log(f"  {n} docs, {c['sents']} sents, {c['records']} records, about∩title {c['about_hits_title'] / n:.3f} ({time.time() - t0:.0f}s)")
        stats = {"docs": n, "sentences": c["sents"], "records": c["records"], "records_per_doc": round(c["records"] / max(n, 1), 2),
                 "about_in_title": round(c["about_hits_title"] / max(n, 1), 3), "errors": c["errors"], "top_actions": verbs.most_common(25),
                 "seconds": round(time.time() - t0, 1), "out": str(out_path)}
        log(json.dumps({k: v for k, v in stats.items() if k != "top_actions"}))
        return stats
