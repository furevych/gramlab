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
            "naming people by the names given and keeping the verbs of the facts. One sentence per fact, no more; "
            "if the facts are thin, write less. Do not invent events, motives or outcomes.\n\n"
            f"Main people and places: {ents}\n\nFacts (who → did what → to whom; [negated] means it did not happen):\n{facts}\n\n"
            f"Sentences from the chapter:\n{keys}\n\nSummary:")


IRREGULAR_PAST = {"be": "was", "have": "had", "do": "did", "go": "went", "say": "said", "make": "made", "take": "took", "come": "came",
                  "see": "saw", "know": "knew", "get": "got", "give": "gave", "find": "found", "think": "thought", "tell": "told",
                  "become": "became", "leave": "left", "feel": "felt", "bring": "brought", "begin": "began", "keep": "kept", "hold": "held",
                  "write": "wrote", "stand": "stood", "hear": "heard", "let": "let", "mean": "meant", "set": "set", "meet": "met",
                  "run": "ran", "pay": "paid", "sit": "sat", "speak": "spoke", "lie": "lay", "lead": "led", "read": "read", "grow": "grew",
                  "lose": "lost", "fall": "fell", "send": "sent", "build": "built", "understand": "understood", "draw": "drew",
                  "break": "broke", "spend": "spent", "cut": "cut", "rise": "rose", "drive": "drove", "buy": "bought", "wear": "wore",
                  "choose": "chose", "seek": "sought", "throw": "threw", "catch": "caught", "deal": "dealt", "win": "won", "forget": "forgot",
                  "put": "put", "show": "showed", "strike": "struck", "sell": "sold", "teach": "taught", "fight": "fought", "shake": "shook",
                  "ride": "rode", "bear": "bore", "bid": "bade", "forbid": "forbade", "sing": "sang", "swear": "swore", "hide": "hid"}


def past(verb):
    v = verb.lower()
    if v in IRREGULAR_PAST:
        return IRREGULAR_PAST[v]
    if v.endswith("e"):
        return v + "d"
    if v.endswith("y") and len(v) > 2 and v[-2] not in "aeiou":
        return v[:-1] + "ied"
    if len(v) <= 4 and v[-1] not in "aeiouwxy" and v[-2] in "aeiou" and v[-3] not in "aeiou" and v[-2:] not in ("en", "on", "er", "el", "et", "it"):
        return v + v[-1] + "ed"
    return v + "ed"


_WN = None


def is_verb(lemma):
    """Layer-0 check for the writer: the action must be a verb WordNet knows (drops 'quite', 'twice' … that the
    live linker sometimes takes for a verb)."""
    global _WN
    if _WN is None:
        try:
            from ..core.wordnet import WordNet
            _WN = WordNet()
        except Exception:
            _WN = False
    return True if _WN is False else bool(_WN.synsets(lemma, "v"))


def clean_skeleton(skeleton):
    out = []
    for r in skeleton:
        m = re.match(r"(.+?) → (.+?) → (.+?)(?: \[(\w+)\])?$", r)
        if m and is_verb(m.group(2)):
            out.append(r)
    return out


RELATIONAL = {"wife", "husband", "father", "mother", "daughter", "son", "sister", "brother", "mind", "character", "friend", "family",
              "estate", "house", "life", "opinion", "feeling", "heart", "hand", "head", "eye", "voice", "temper", "manner", "fortune",
              "income", "debt", "health", "spirit", "attention", "regard", "affection", "judgement", "judgment", "word", "promise",
              "letter", "carriage", "home", "room", "seat", "place", "conduct", "duty", "consent", "approbation", "society", "company",
              "acquaintance", "neighbour", "neighbor", "guest", "visitor", "tenant", "servant", "name", "age", "youth", "beauty", "pride"}
MASS_OR_ABSTRACT = {"nothing", "anything", "something", "everything", "money", "time", "news", "advice", "information", "happiness",
                    "pleasure", "pain", "comfort", "attention", "satisfaction", "difficulty", "trouble", "regret", "shame", "hope",
                    "courage", "patience", "interest", "notice", "credit", "praise", "blame", "love", "respect", "esteem", "sense"}


def _noun_phrase(label, kind, actor_gender):
    """A readable noun phrase for a noun entity: his/her for relational nouns when the actor is a known person,
    a/an for ordinary count nouns, bare for mass/abstract nouns and names."""
    if kind != "noun":
        return label
    w = label.lower()
    if w in RELATIONAL and actor_gender in ("m", "f"):
        return ("his " if actor_gender == "m" else "her ") + label
    if w in MASS_OR_ABSTRACT or w.endswith("s") and not w.endswith("ss"):
        return label
    return ("an " if w[:1] in "aeiou" else "a ") + label


def render_skeleton(skeleton, limit=6, analysis=None):
    """Deterministic prose from the skeleton records: faithful by construction, plain by design. With the analysis,
    noun arguments get a determiner or a possessive ("found an occupation", "lost his wife")."""
    kinds, gender = {}, {}
    if analysis is not None:
        reg = analysis.reg
        for eid, lab in reg.label.items():
            kinds[lab] = reg.kind.get(eid, "noun")
            g = getattr(reg, "gender", {}).get(eid)
            if g:
                gender[lab] = g
    out = []
    for r in clean_skeleton(skeleton)[:limit]:
        m = re.match(r"(.+?) → (.+?) → (.+?)(?: \[(\w+)\])?$", r)
        a, v, p, st = m.groups()
        verb = past(v) if st != "negated" else "did not " + v
        subj = _noun_phrase(a, kinds.get(a, "name"), None)
        subj = subj[:1].upper() + subj[1:]
        obj = _noun_phrase(p, kinds.get(p, "name"), gender.get(a))
        out.append(f"{subj} {verb} {obj}.")
    return " ".join(out)


class Reader:
    def __init__(self, models_dir="results", generate=None, resolver=None, strict=True):
        self.system = System.default(models_dir, resolver=resolver)
        self.generate = generate
        self.strict = strict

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
        return {"records_in_summary": len(verdicts), "supported": c["supported"], "reversed": c["reversed"], "status_conflict": c["status_conflict"],
                "unsupported": c["unsupported"], "supported_rate": round(c["supported"] / len(verdicts), 3) if verdicts else None, "details": verdicts}

    def discipline(self, summary_text, source_doc, strict=True):
        """Sentence-level gate on the writer's output: keep a sentence only if every record it asserts is supported
        by the chapter and it asserts at least one. strict=False also keeps sentences that assert no record at all
        but name an entity of the chapter (fluent, but unverifiable — run 25 v4 showed the writer slips invention
        through exactly there: "She loved Russell despite their differences"). The writer may phrase; it may not add."""
        sents = [x for x in re.split(r"(?<=[.!?])\s+", summary_text.strip()) if x]
        an = source_doc.layers["analysis"]
        known = {w.lower() for lab in an.reg.label.values() for w in re.findall(r"[A-Za-z]+", lab) if len(w) > 2}
        kept, dropped = [], []
        for sent in sents:
            chk = self.check(sent, source_doc)
            if chk["records_in_summary"] == 0:
                ok = (not strict) and any(w.lower() in known for w in re.findall(r"[A-Z][a-z]+", sent))
            else:
                ok = chk["supported"] == chk["records_in_summary"]
            (kept if ok else dropped).append(sent)
        return " ".join(kept), dropped

    def read_chapter(self, text, cid="ch"):
        doc = self.system.run(text, cid, upto="direction")
        about = doc.layers["about"]; sk = doc.layers["skeleton"]
        out = {"id": cid, "sentences": len(doc.layers["sentences"]), "records": len(doc.layers["analysis"].records),
               "about": [a[0] for a in about[:8]], "skeleton": sk["records"], "key_sentences": sk["sentences"][:5],
               "direction": {k: v for k, v in doc.layers["direction"].items() if k != "records_checked"}}
        if self.generate is not None:
            t = time.time()
            prompt = build_prompt(about, clean_skeleton(sk["records"]), sk["sentences"])
            raw = self.generate(prompt).strip()
            out["summary_raw"] = raw
            out["generation_seconds"] = round(time.time() - t, 1)
            out["faithfulness_raw"] = self.check(raw, doc)
            kept, dropped = self.discipline(raw, doc, self.strict)
            out["dropped_sentences"] = dropped
            if len(re.findall(r"[.!?]", kept)) < 2:          # the writer added more than it kept: fall back to the skeleton
                kept = render_skeleton(sk["records"], analysis=doc.layers["analysis"]); out["fallback"] = True
            out["summary"] = kept
            out["faithfulness"] = self.check(kept, doc)
        else:
            out["summary"] = render_skeleton(sk["records"], analysis=doc.layers["analysis"]); out["fallback"] = True
            out["faithfulness"] = self.check(out["summary"], doc)
        return out, doc

    def read_book(self, text, max_chapters=None, log=print):
        chapters = split_chapters(text)
        if max_chapters:
            chapters = chapters[:max_chapters]
        results, all_recs, all_raw = [], Counter(), Counter()
        t0 = time.time()
        for i, ch in enumerate(chapters):
            r, doc = self.read_chapter(ch, f"ch{i + 1}")
            results.append(r)
            for k in ("supported", "reversed", "status_conflict", "unsupported"):
                all_recs[k] += r["faithfulness"][k]
                if "faithfulness_raw" in r:
                    all_raw[k] += r["faithfulness_raw"][k]
            if r.get("fallback"):
                all_recs["fallback_chapters"] += 1
            log(f"chapter {i + 1}/{len(chapters)}: {r['sentences']} sents, {r['records']} records, about {r['about'][:4]}, "
                f"faithful raw {r.get('faithfulness_raw', {}).get('supported_rate', '-')} -> disciplined {r['faithfulness']['supported_rate']}"
                f"{' (fallback)' if r.get('fallback') else ''} ({time.time() - t0:.0f}s)")
        book_doc = self.system.run(" ".join(chapters), "book", upto="skeleton")
        book = {"about": [a[0] for a in book_doc.layers["about"][:12]], "skeleton": book_doc.layers["skeleton"]["records"],
                "sentences": len(book_doc.layers["sentences"]), "records": len(book_doc.layers["analysis"].records)}
        def total(c):
            tot = sum(c[k] for k in ("supported", "reversed", "status_conflict", "unsupported")) or 1
            return {**c, "supported_rate": round(c["supported"] / tot, 3)}
        return {"chapters": results, "book": book, "faithfulness_total": total(all_recs), "faithfulness_raw_total": total(all_raw) if all_raw else None,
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
