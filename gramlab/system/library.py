"""Your own material: add an article (pasted text, a text/markdown file, or a Wikipedia title/URL) to a personal shard
that the app searches beside the general index and the domain shards. No retraining: the tagger, linker and typer
are trained on treebanks, not on the corpus; new text only needs indexing, and facts/records are read at question
time.

    python -m gramlab.system.local add --title "Magnesium" --wiki            # fetch the Wikipedia article
    python -m gramlab.system.local add --title "My notes" --file notes.txt
    python -m gramlab.system.local add --url https://en.wikipedia.org/wiki/Potassium
    POST /api/add  {"title": ..., "text": ...}  |  {"wiki": "Magnesium"}  |  {"url": ...}

Documents live in <data>/user/docs.jsonl (one line per document: title, text, source, added); the shard
<data>/bm25_user/ is rebuilt from them (seconds for hundreds of articles) and reloaded without a restart. Removing a
document: `local forget --title X` deletes its line and rebuilds. Full text is kept — the 100-word cut applies only to
the general index.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import urllib.request


def user_dir(d):
    p = d / "user"; p.mkdir(parents=True, exist_ok=True)
    return p


def docs_path(d):
    return user_dir(d) / "docs.jsonl"


def read_docs(d):
    p = docs_path(d)
    if not p.exists():
        return []
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def write_docs(d, docs):
    with open(docs_path(d), "w", encoding="utf-8") as f:
        for r in docs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def fetch_wikipedia(title_or_url: str, lang="en"):
    """Plain-text extract of one Wikipedia article through the public API (CC BY-SA; the source URL is kept)."""
    m = re.match(r"https?://(\w+)\.wikipedia\.org/wiki/(.+)$", title_or_url.strip())
    if m:
        lang, title = m.group(1), urllib.parse.unquote(m.group(2)).replace("_", " ")
    else:
        title = title_or_url.strip()
    q = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1, "format": "json", "titles": title})
    req = urllib.request.Request(f"https://{lang}.wikipedia.org/w/api.php?{q}", headers={"User-Agent": "gramlab/0.1 (personal research tool)"})
    data = json.load(urllib.request.urlopen(req, timeout=30))
    pages = data.get("query", {}).get("pages", {})
    for pid, page in pages.items():
        if pid == "-1" or not page.get("extract"):
            raise ValueError(f"no Wikipedia article titled '{title}'")
        text = re.sub(r"\n==+ (?:See also|References|External links|Further reading|Notes|Bibliography|Sources)[^\n]*\n.*$", "", page["extract"], flags=re.S)
        text = re.sub(r"\n==+ ([^=\n]+?) ==+\n", r"\n\1.\n", text)          # section headings become short lines
        return page["title"], text.strip(), f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(page['title'].replace(' ', '_'))}"
    raise ValueError(f"no Wikipedia article titled '{title}'")


BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
WIKI_UA = "gramlab/0.1 (https://github.com/furevych/gramlab; personal research tool)"


def fetch_debug(url: str):
    """What a fetch sees: status, content type, byte size, title, how many words survive cleaning, first 400 chars —
    for diagnosing 'no readable text' on a site."""
    out = {"url": url}
    try:
        req = urllib.request.Request(url, headers={"User-Agent": BROWSER_UA, "Accept": "text/html,*/*;q=0.5", "Accept-Language": "en-US,en;q=0.8"})
        with urllib.request.urlopen(req, timeout=40) as r:
            out["status"] = r.status; out["content_type"] = r.headers.get("Content-Type"); raw = r.read(2_000_000)
        out["bytes"] = len(raw)
        html = raw.decode("utf-8", errors="replace")
        out["has_main"] = bool(re.search(r"<(main|article)\b", html, re.I)); out["scripts"] = len(re.findall(r"<script\b", html, re.I))
        out["raw_text_words"] = len(re.sub(r"<[^>]+>", " ", re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I)).split())
        try:
            t, text, _ = fetch_url(url)
            out["title"] = t; out["clean_words"] = len(text.split()); out["head"] = text[:400]
        except Exception as e:
            out["clean_error"] = str(e); out["raw_head"] = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))[:400]
            try:
                out["stages"] = clean_html(html)[2]
            except Exception as e2:
                out["stages_error"] = str(e2)
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def fetch_url(url: str, max_words: int = 6000):
    """Any web page → (title, main text, url). Wikipedia goes through its API; other pages are fetched and reduced to
    their readable text: scripts, styles, navigation, headers, footers and menus are dropped, the densest block of
    paragraphs is kept, boilerplate lines (cookie banners, 'read more', short link lists) are removed. PDF links are
    read with pdftotext when available. Nothing is interpreted — the text is stored verbatim with its source URL."""
    url = url.strip()
    if re.match(r"https?://\w+\.wikipedia\.org/wiki/", url):
        return fetch_wikipedia(url)
    if not re.match(r"https?://", url):
        raise ValueError("a source must be an http(s) URL")
    # a browser-like User-Agent: statistics sites (BLS, Census) answer 403 to anything else; fetches stay rate-limited
    # and robots.txt-checked in the project collector, and one-off here
    ua = WIKI_UA if re.search(r"wikimedia|wikipedia|wiktionary|wikidata", url) else BROWSER_UA
    req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept": "text/html,application/pdf,text/plain;q=0.9,*/*;q=0.5", "Accept-Language": "en-US,en;q=0.8"})
    with urllib.request.urlopen(req, timeout=40) as r:
        ctype = (r.headers.get("Content-Type") or "").lower()
        raw = r.read(12_000_000)
    if "pdf" in ctype or url.lower().endswith(".pdf"):
        import subprocess, tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(raw); path = f.name
        try:
            out = subprocess.run(["pdftotext", "-layout", path, "-"], capture_output=True, text=True, timeout=120)
            text = out.stdout
        except Exception as e:
            raise ValueError(f"PDF needs pdftotext (poppler) installed: {e}")
        finally:
            os.unlink(path)
        title = url.rsplit("/", 1)[-1]
        return title, " ".join(text.split()[:max_words]), url
    enc = "utf-8"
    m = re.search(r"charset=([\w-]+)", ctype)
    if m:
        enc = m.group(1)
    html = raw.decode(enc, errors="replace")
    tm = re.search(r"<title[^>]*>(.*?)</title>", html, re.S | re.I)
    title = re.sub(r"\s+", " ", _unescape(tm.group(1))).strip() if tm else url
    title = re.split(r"\s+[|–—-]\s+", title)[0].strip() or url
    text, words, _stages = clean_html(html)
    if len(words) < 40:
        raise ValueError("the page has no readable text (login wall, script-rendered page, or an image/PDF link) — paste the text instead")
    return title, " ".join(words[:max_words]), url


def _strip_tags(body: str) -> str:
    body = re.sub(r"<br\s*/?>|</p>|</div>|</h\d>|</li>|</tr>|</section>|</blockquote>|</dd>|</dt>", "\n", body, flags=re.I)
    body = re.sub(r"<td[^>]*>|<th[^>]*>", " | ", body, flags=re.I)
    return _unescape(re.sub(r"<[^>]+>", " ", body))


def _readable_lines(text: str, loose: bool = False):
    lines = []
    for ln in text.splitlines():
        ln = re.sub(r"[ \t]+", " ", ln).strip()
        if not ln:
            continue
        words = ln.split()
        if loose:
            if len(words) >= 3:
                lines.append(ln)
            continue
        if len(words) < 6 and not re.search(r"\d", ln):
            continue                                            # menus, link lists, labels
        if re.search(r"cookie|privacy policy|all rights reserved|sign in|subscribe|read more|share this|advertisement", ln, re.I) and len(words) < 25:
            continue
        if re.search(r"[{};]\s*$|\bfunction\s*\(|\bvar\s+\w+\s*=|window\.|document\.", ln) and len(words) < 60:
            continue                                            # a script that leaked through a broken tag
        lines.append(ln)
    return lines


def clean_html(html: str):
    """HTML → (text, words, stages). Scripts and styles go first (a '<!--' inside a script used to swallow the closing
    tag and leak code into the text), then comments and chrome; the main container is used when it holds most of
    the text, and each stage falls back to the next when it yields too little."""
    stages = {}
    body = html
    for tag in ("script", "style", "noscript", "template", "svg", "iframe", "select", "button", "textarea"):
        body = re.sub(r"<" + tag + r"\b[^>]*>[\s\S]*?</" + tag + r"\s*>", " ", body, flags=re.I)
    # not <form>: ASP.NET sites (NIH ODS, many .gov pages) wrap the whole page in one form
    body = re.sub(r"<script\b[^>]*/>", " ", body, flags=re.I)
    body = re.sub(r"<!--[\s\S]*?-->", " ", body)
    for tag in ("nav", "header", "footer", "aside"):
        body = re.sub(r"<" + tag + r"\b[^>]*>[\s\S]*?</" + tag + r"\s*>", " ", body, flags=re.I)
    whole = body
    stages["whole_words"] = len(_strip_tags(whole).split())
    candidates = []
    for mm in re.finditer(r"<(article|main)\b[^>]*>([\s\S]*?)</\1\s*>", body, re.I):
        candidates.append(mm.group(2))
    # the largest main/article block, if it carries at least 30% of the text
    candidates.sort(key=lambda b: -len(_strip_tags(b)))
    tries = []
    if candidates and len(_strip_tags(candidates[0]).split()) > max(100, 0.3 * stages["whole_words"]):
        tries.append(("main", candidates[0]))
    tries.append(("body", whole))
    text, words = "", []
    for name, b in tries:
        lines = _readable_lines(_strip_tags(b))
        stages[name] = len(" ".join(lines).split())
        if stages[name] >= 40:
            text = "\n".join(lines); words = text.split(); break
    if len(words) < 40:
        lines = _readable_lines(_strip_tags(whole), loose=True)
        stages["loose"] = len(" ".join(lines).split())
        text = "\n".join(lines); words = text.split()
    return text, words, stages


def _unescape(t):
    import html as _h
    return _h.unescape(t)


def add_document(d, title: str, text: str, source: str = "", replace=True):
    docs = read_docs(d)
    # near-duplicate of something already in the library (a mirror, the same page under another address): keep one
    # copy, note the other address on it — support in synthesis counts independent sources only
    try:
        from .project import Dedup, canonical_url
        if source and source.startswith("http"):
            source = canonical_url(source)
        others = [x for x in docs if x.get("title") != title]
        if others:
            dd = Dedup(others)
            if dd.novelty(text) < 0.3:
                k, t, j = dd.closest(text)
                for x in docs:
                    if x.get("title") == t:
                        also = x.setdefault("also", [])
                        if source and source not in also and source != x.get("source"):
                            also.append(source)
                write_docs(d, docs)
                info = rebuild(d, docs)
                info["duplicate_of"] = t; info["novelty"] = dd.novelty(text)
                return info
    except Exception:
        pass
    if replace:
        docs = [r for r in docs if r["title"] != title]
    docs.append({"title": title, "text": text, "source": source, "added": time.strftime("%Y-%m-%d %H:%M"), "words": len(text.split())})
    write_docs(d, docs)
    return rebuild(d, docs)


def forget(d, title: str):
    docs = [r for r in read_docs(d) if r["title"] != title]
    write_docs(d, docs)
    return rebuild(d, docs)


def rebuild(d, docs=None):
    """Rebuild the personal shard from docs.jsonl: full text, ~100-word passages, consecutive per article."""
    from ..retrieval import BM25Index, split_passages
    docs = read_docs(d) if docs is None else docs
    out = d / "bm25_user"
    if not docs:
        for f in out.glob("*") if out.exists() else []:
            f.unlink()
        return {"documents": 0, "passages": 0}
    pairs = []
    for r in docs:
        pairs += [(r["title"], p) for p in split_passages(r["text"], max_words=100, min_words=10) if len(p.split()) >= 5]
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        BM25Index.build(pairs, str(out), log_every=10 ** 9)
    return {"documents": len(docs), "passages": len(pairs), "shard": str(out)}
