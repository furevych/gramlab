"""Draw the gym's question sets from NQ-open (real, anonymised Google queries with short answers from Wikipedia;
Google Research, Lee et al. 2019). train.jsonl: 10,000 to learn from. holdout.jsonl: 400 from the separate dev file,
only ever used to measure.   python scripts/make_gym_set.py <NQ-open.train.jsonl> <NQ-open.dev.jsonl>"""
import json, random, re, sys
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "gramlab" / "system" / "data" / "gym"
T = {
 "med": r"\b(disease|symptoms?|blood|heart|brain|cells?|bones?|muscles?|nerves?|hormones?|vitamins?|drugs?|medic\w*|doctor|hospital|cancer|virus|bacteria|infection|protein|enzymes?|lungs?|kidneys?|liver|skin|surgery|body|dna|rna|gene|genes|immune|antibod\w+|stomach|intestines?|pregnan\w+|vaccines?|diabetes|pain|artery|arteries|veins?|tissue)\b",
 "fin": r"\b(bank|banks|banking|tax|taxes|money|econom\w+|inflation|stocks?|bonds?|federal reserve|interest rates?|gdp|currency|dollars?|trade|markets?|debt|budget|loans?|credit|income|wage|wages|insurance|company|companies|ceo|price|prices|fund|treasury|investment|corporation|business)\b",
 "it": r"\b(computers?|software|internet|programming|data|network|networks|algorithm|cpu|memory|windows|linux|android|iphone|apple|google|microsoft|web|website|email|server|database|code|digital|wifi|usb|operating system|browser|java|python|sql|encryption|chip|processor)\b"}
FUN = re.compile(r"\b(sing|sings|sang|song|lyrics|album|movie|film|episode|season|actor|actress|play|plays|played|cast|show|nfl|nba|mlb|super bowl|world cup|team|league|character|voice|game of thrones|walking dead|idol|series)\b", re.I)
def topic(q):
    return next((k for k, rx in T.items() if re.search(rx, q, re.I)), "general")
def draw(path, n, seed, cap):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    rnd = random.Random(seed); rnd.shuffle(rows)
    by = {"med": [], "fin": [], "it": [], "general": []}
    for r in rows:
        q = r["question"].strip(); t = topic(q)
        if FUN.search(q) and t == "general":
            continue                                   # songs, casts and match results: not what this system is for
        by[t].append({"question": q, "answer": r["answer"], "topic": t})
    out = []
    for t in ("med", "fin", "it"):
        out += by[t][: cap]
    out += by["general"][: n - len(out)]
    rnd.shuffle(out)
    return out[:n]
for name, path, n, cap in (("train", sys.argv[1], 10000, 2000), ("holdout", sys.argv[2], 400, 80)):
    rows = draw(path, n, 7, cap)
    with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"id": f"{name[0]}{i}", **r}, ensure_ascii=False) + "\n")
    from collections import Counter
    print(name, len(rows), Counter(r["topic"] for r in rows))
