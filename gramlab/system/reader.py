"""The reader: long text in, per-chapter structured analysis + prose summary out, every summary checked against the records.

    from gramlab.system.reader import Reader
    R = Reader(models_dir="results", generate=gen)          # gen: callable(prompt) -> str, or None (skeleton only)
    out = R.read_book(text)                                  # splits on 'Chapter N' headings; falls back to ~60-sentence blocks
    out["chapters"][0]["summary"], out["chapters"][0]["faithfulness"], out["book"]["about"]

Faithfulness: the generated summary is itself run through the front end + linker; each record it asserts is looked up in
the chapter's records — supported (same actor/action/patient), reversed (actor and patient swapped), status conflict
(negated vs asserted), or unsupported (not in the source). This is the direction verifier applied to the writer's output.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter

from .board import System

CHAPTER_RE = re.compile(r"\n\s*(?:CHAPTER|Chapter)\s+([IVXLC]+|\d+)[^\n]*\n")


def split_chapters(text, fallback_sentences=60):
    parts = CHAPTER_RE.split(text)
    if len(parts) >= 5:                                        # heading, body, heading, body ...
        bodies = [p.strip() for p in parts[2::2]]
        return [b for b in bodies if len(b) > 200]
    # fallback: fixed blocks of sentences
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    return [" ".join(sents[i:i + fallback_sentences]) for i in range(0, len(sents), fallback_sentences)]


def build_prompt(about, skeleton, sentences, max_facts=14):
    ents = ", ".join(a[0] for a in about[:6])
    facts = "\n".join(f"- {r}" for r in skeleton[:max_facts])
    keys = "\n".join(f"- {s}" for s in sentences[:5])
    return ("You summarise a chapter of a book for a reader who has not read it. Write 4-6 plain sentences, past tense, "
            "naming people by the names given. Use ONLY the facts listed; if the facts are thin, write less. "
            "Do not invent events, motives or outcomes.\n\n"
            f"Main people and places: {ents}\n\nFacts (who → did what → to whom; [negated] means it did not happen):\n{facts}\n\n"
            f"Sentences from the chapter:\n{keys}\n\nSummary:")


class Reader:
    def __init__(self, models_dir="results", generate=None, resolver=None):
        self.system = System.default(models_dir, resolver=resolver)
        self.generate = generate

    def check(self, summary_text, source_doc):
        """Run the summary through the same front end + linker; compare its records with the chapter's."""
        sdoc = self.system.run(summary_text, "summary", upto="entities")
        san = sdoc.layers["analysis"]; an = source_doc.layers["analysis"]
        lab_s, lab = san.reg.label, an.reg.label
        src = {}
        for a, v, p, st, si in an.records:
            src.setdefault((lab[a].lower(), v, lab[p].lower()), set()).add(st)
        verdicts = []
        for a, v, p, st, si in san.records:
            key = (lab_s[a].lower(), v, lab_s[p].lower()); rev = (key[2], v, key[0])
            if key in src:
                verdict = "supported" if st in src[key] or ("asserted" in src[key] and st == "asserted") else "status_conflict"
            elif rev in src:
                verdict = "reversed"
            else:
                verdict = "unsupported"
            verdicts.append({"record": f"{key[0]} → {v} → {key[2]}" + ("" if st == "asserted" else f" [{st}]"), "verdict": verdict})
        c = Counter(x["verdict"] for x in verdicts)
        n = max(len(verdicts), 1)
        return {"records_in_summary": len(verdicts), "supported": c["supported"], "reversed": c["reversed"], "status_conflict": c["status_conflict"],
                "unsupported": c["unsupported"], "supported_rate": round(c["supported"] / n, 3), "details": verdicts}

    def read_chapter(self, text, cid="ch"):
        doc = self.system.run(text, cid, upto="direction")
        about = doc.layers["about"]; sk = doc.layers["skeleton"]
        out = {"id": cid, "sentences": len(doc.layers["sentences"]), "records": len(doc.layers["analysis"].records),
               "about": [a[0] for a in about[:8]], "skeleton": sk["records"], "key_sentences": sk["sentences"][:5],
               "direction": {k: v for k, v in doc.layers["direction"].items() if k != "records_checked"}}
        if self.generate is not None:
            t = time.time()
            prompt = build_prompt(about, sk["records"], sk["sentences"])
            summary = self.generate(prompt).strip()
            out["summary"] = summary
            out["generation_seconds"] = round(time.time() - t, 1)
            out["faithfulness"] = self.check(summary, doc)
        return out, doc

    def read_book(self, text, max_chapters=None, log=print):
        chapters = split_chapters(text)
        if max_chapters:
            chapters = chapters[:max_chapters]
        results, all_recs = [], Counter()
        t0 = time.time()
        for i, ch in enumerate(chapters):
            r, doc = self.read_chapter(ch, f"ch{i + 1}")
            results.append(r)
            if "faithfulness" in r:
                for k in ("supported", "reversed", "status_conflict", "unsupported"):
                    all_recs[k] += r["faithfulness"][k]
            log(f"chapter {i + 1}/{len(chapters)}: {r['sentences']} sents, {r['records']} records, about {r['about'][:4]}"
                + (f", faithful {r['faithfulness']['supported_rate']}" if "faithfulness" in r else "") + f" ({time.time() - t0:.0f}s)")
        book_doc = self.system.run(" ".join(chapters), "book", upto="skeleton")
        book = {"about": [a[0] for a in book_doc.layers["about"][:12]], "skeleton": book_doc.layers["skeleton"]["records"],
                "sentences": len(book_doc.layers["sentences"]), "records": len(book_doc.layers["analysis"].records)}
        tot = sum(all_recs.values()) or 1
        return {"chapters": results, "book": book, "faithfulness_total": {**all_recs, "supported_rate": round(all_recs["supported"] / tot, 3)} if sum(all_recs.values()) else None,
                "seconds": round(time.time() - t0, 1)}


def hf_generator(model_name="Qwen/Qwen2.5-1.5B-Instruct", max_new_tokens=180, device="cpu"):
    """A generate(prompt) callable over a local Hugging Face chat model (CPU by default)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32 if device == "cpu" else torch.float16).to(device).eval()

    def generate(prompt):
        msgs = [{"role": "system", "content": "You are a careful, literal summariser."}, {"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        enc = tok(text, return_tensors="pt").to(device)
        ids = enc["input_ids"]
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.1)
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    return generate
