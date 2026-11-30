"""Validate an external data module against docs/DATA_SPEC.md before it is indexed.

    python scripts/validate_module.py <module folder or .jsonl file> [--strict]

Checks per record: required fields; a resolvable-looking source URL/DOI; tier-3 publishers in a tier-1 module;
licence stated; text length 80–2,000 words; sentences naming a subject (≤30% start with a pronoun); numbers with a
unit or year; duplicate titles; control characters. Writes report.json next to the data; exit code 0 only when every
record passes (warnings allowed unless --strict).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REQUIRED = ["title", "text", "source", "publisher", "date", "type", "domain", "tier", "license", "language"]
TYPES = {"paper", "review", "filing", "statistics", "regulator", "reference", "notes", "dataset", "standard"}
DOMAINS = {"medical", "chemfood", "finance", "it", "general"}
LICENSES = re.compile(r"public domain|cc[- ]by|cc0|terms of use|own notes|permit|open government|ogl|mit|apache", re.I)
TIER3 = re.compile(r"\b(?:blog|forum|reddit|quora|medium\.com|wikihow|pinterest|facebook|twitter|x\.com|tiktok|youtube|substack|press release|marketing|sponsored|chatgpt|gpt|ai-generated)\b", re.I)
PRON_START = re.compile(r"^\s*(?:it|its|they|their|he|she|his|her|this|these|those|the company|the drug|the medication|the firm|the product)\b", re.I)
NUM = re.compile(r"\b\d[\d,]*\.?\d*\b")
NUM_OK = re.compile(r"\b\d[\d,]*\.?\d*\s*(?:%|percent|mg|g|kg|mcg|µg|ml|l\b|hours?|days?|weeks?|months?|years?|billion|million|trillion|bn|m\b|usd|eur|\$|€|£|units?|people|employees|per|basis points|bp|°c|°f|km|miles?|m\b|cm|mm|kcal|calories|iu)\b|\b(?:19|20)\d{2}\b|(?:\$|US\$|€|£)\s?\d", re.I)
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def check(rec, idx, module_tier, titles_seen):
    errs, warns = [], []
    for k in REQUIRED:
        if not str(rec.get(k, "")).strip():
            errs.append(f"missing {k}")
    text = str(rec.get("text", ""))
    src = str(rec.get("source", ""))
    if src and not re.match(r"^(?:https?://\S+|doi:\S+|10\.\d{4,}/\S+|isbn:?\s*[\d\-X]+)$", src.strip(), re.I):
        errs.append("source is not a URL/DOI/ISBN")
    pub = str(rec.get("publisher", "")) + " " + src
    if TIER3.search(pub) and int(rec.get("tier", module_tier) or module_tier) <= 2:
        errs.append("tier-3 publisher (blog/forum/social/marketing/AI) in a tier-1/2 record")
    if rec.get("license") and not LICENSES.search(str(rec["license"])):
        warns.append(f"licence not recognised: {rec['license']!r}")
    if rec.get("type") and str(rec["type"]).lower() not in TYPES:
        warns.append(f"type {rec['type']!r} not in {sorted(TYPES)}")
    if rec.get("domain") and str(rec["domain"]).lower() not in DOMAINS:
        warns.append(f"domain {rec['domain']!r} not in {sorted(DOMAINS)}")
    if rec.get("date") and not re.match(r"^\d{4}(?:-\d{2}(?:-\d{2})?)?$", str(rec["date"])):
        warns.append(f"date {rec['date']!r} is not ISO (YYYY, YYYY-MM or YYYY-MM-DD)")
    words = len(text.split())
    if words < 80:
        errs.append(f"text too short ({words} words; minimum 80)")
    elif words > 2000:
        warns.append(f"text long ({words} words; split by section)")
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", text):
        errs.append("control characters in text")
    if re.search(r"^\s*(?:#|\*|-|\d+\.)\s", text, re.M):
        warns.append("headings or bullet fragments inside text — write sentences")
    sents = [s for s in SENT.split(text.strip()) if len(s.split()) >= 3]
    if sents:
        pron = sum(1 for s in sents if PRON_START.match(s))
        if pron / len(sents) > 0.3:
            errs.append(f"{pron}/{len(sents)} sentences start with a pronoun or 'the company' — name the subject")
        title_w = [w for w in re.findall(r"[A-Za-z][\w-]+", str(rec.get("title", ""))) if len(w) > 2]
        if title_w and not any(w.lower() in text.lower() for w in title_w):
            errs.append("the title's subject never appears in the text")
    nums = NUM.findall(text)
    bare = [n for n in nums if not any(NUM_OK.search(s) for s in sents if n in s)]
    if nums and len(bare) > len(nums) / 2:
        warns.append(f"{len(bare)}/{len(nums)} numbers without unit or year")
    if re.search(r"\b(?:best|leading|world-class|unmatched|revolutionary|cutting-edge)\b", text, re.I):
        warns.append("marketing adjectives in text")
    t = str(rec.get("title", "")).strip().lower()
    if t in titles_seen:
        errs.append(f"duplicate title {rec.get('title')!r}")
    titles_seen.add(t)
    return errs, warns


def main(argv=None):
    args = argv or sys.argv[1:]
    if not args:
        print(__doc__); return 2
    strict = "--strict" in args
    target = Path([a for a in args if not a.startswith("--")][0])
    files = [target] if target.is_file() else sorted(target.rglob("*.jsonl"))
    man = target / "module.json" if target.is_dir() else target.parent / "module.json"
    module_tier = 1
    if man.exists():
        try:
            module_tier = int(json.load(open(man, encoding="utf-8")).get("tier", 1))
        except Exception:
            pass
    report, n_ok, n_err, n_warn, titles = [], 0, 0, 0, set()
    for f in files:
        for i, line in enumerate(open(f, encoding="utf-8"), 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception as e:
                report.append({"file": f.name, "line": i, "errors": [f"not JSON: {e}"], "warnings": []}); n_err += 1; continue
            errs, warns = check(rec, i, module_tier, titles)
            if errs:
                n_err += 1
            elif warns:
                n_warn += 1
            else:
                n_ok += 1
            if errs or warns:
                report.append({"file": f.name, "line": i, "title": rec.get("title"), "errors": errs, "warnings": warns})
    out = (target if target.is_dir() else target.parent) / "report.json"
    json.dump({"files": [str(f) for f in files], "ok": n_ok, "with_warnings": n_warn, "with_errors": n_err, "records": report}, open(out, "w", encoding="utf-8"), indent=1)
    print(f"{len(files)} file(s): {n_ok} ok, {n_warn} with warnings, {n_err} with errors -> {out}")
    for r in report[:40]:
        for e in r["errors"]:
            print(f"  ERROR  {r['file']}:{r['line']} {r.get('title', '')!r}: {e}")
        for w in r["warnings"]:
            print(f"  warn   {r['file']}:{r['line']} {r.get('title', '')!r}: {w}")
    return 1 if n_err or (strict and n_warn) else 0


if __name__ == "__main__":
    sys.exit(main())
