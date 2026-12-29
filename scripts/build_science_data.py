"""Writes gramlab/system/data/science/facts.json and data/gym/science.jsonl from openly licensed sources. Run once per update:
    pip install --target /tmp/sci/lib mendeleev ; git clone https://github.com/uberspot/OpenTriviaQA /tmp/sci/otq
    python scripts/build_science_data.py /tmp/sci/lib /tmp/sci/otq"""
import glob, json, random, re, sqlite3, sys
from pathlib import Path
import scipy.constants as sc

ROOT = Path(__file__).resolve().parents[1] / "gramlab" / "system" / "data"
lib, otq = sys.argv[1:3]
KEEP = {"C": "graphite", "P": "white", "S": "monoclinic", "Sn": "white", "Se": "gray", "As": "gray", "Sb": "gray", "Bk": "β form"}
c = sqlite3.connect(glob.glob(lib + "/mendeleev/*.db")[0]); phase = {}
for sym, al, mp, bp, sub in c.execute("select e.symbol,p.allotrope,p.melting_point,p.boiling_point,p.is_sublimation_point from phasetransitions p join elements e using(atomic_number)"):
    if KEEP.get(sym) in (None, al):
        phase[sym] = (al or "", mp, bp, bool(sub))
elements = []
for z, sym, name, w, period, group, series, dens, en, conf, year, who, radio in c.execute("""select e.atomic_number,e.symbol,e.name,e.atomic_weight,e.period,e.group_id,s.name,e.density,e.en_pauling,e.electronic_configuration,
        e.discovery_year,e.discoverers,e.is_radioactive from elements e left join series s on s.id=e.series_id order by 1"""):
    al, mp, bp, sub = phase.get(sym, ("", None, None, False)); elements.append([z, sym, name, w, period, group, series, dens, en, conf, year, (who or "").strip(" ."), int(bool(radio)), al, mp, bp, int(sub)])
constants = [[k, v, u, e] for k, (v, u, e) in sc.physical_constants.items() if not re.search(r"\{|eV |relationship|in (?:MeV|GHz|K|T|MHz|eV|u|Hz)\b|energy equivalent", k)]
LAB = ["mass_1e24_kg", "diameter_km", "density_kg_m3", "gravity_m_s2", "escape_velocity_km_s", "rotation_hours", "day_hours", "distance_from_sun_million_km", "year_days", "temperature_c", "moons", "rings"]
P = {  # NASA Planetary Fact Sheet, metric, read 2026-12-28: https://nssdc.gsfc.nasa.gov/planetary/factsheet/
    "Mercury": [.330, 4879, 5429, 3.7, 4.3, 1407.6, 4222.6, 57.9, 88.0, 167, 0, 0], "Venus": [4.87, 12104, 5243, 8.9, 10.4, -5832.5, 2802.0, 108.2, 224.7, 464, 0, 0],
    "Earth": [5.97, 12756, 5514, 9.8, 11.2, 23.9, 24.0, 149.6, 365.2, 15, 1, 0], "Moon": [.073, 3475, 3340, 1.6, 2.4, 655.7, 708.7, None, 27.3, -20, 0, 0],
    "Mars": [.642, 6792, 3934, 3.7, 5.0, 24.6, 24.7, 228.0, 687.0, -65, 2, 0], "Jupiter": [1898, 142984, 1326, 23.1, 59.5, 9.9, 9.9, 778.5, 4331, -110, 95, 1],
    "Saturn": [568, 120536, 687, 9.0, 35.5, 10.7, 10.7, 1432.0, 10747, -140, 274, 1], "Uranus": [86.8, 51118, 1270, 8.7, 21.3, -17.2, 17.2, 2867.0, 30589, -195, 28, 1],
    "Neptune": [102, 49528, 1638, 11.0, 23.5, 16.1, 16.1, 4515.0, 59800, -200, 16, 1], "Pluto": [.0130, 2376, 1850, .6, 1.2, -153.3, 153.3, 5906.4, 90560, -225, 5, 0]}
(ROOT / "science").mkdir(exist_ok=True)
(ROOT / "science" / "facts.json").write_text(json.dumps({"sources": {"elements": "mendeleev 1.4.0 (MIT), Lukasz Mentel", "constants": "CODATA 2022 (NIST), through SciPy", "planets": "NASA Planetary Fact Sheet, read 2026-12-28"},
    "elements": elements, "constants": constants, "planet_columns": LAB, "planets": P}, ensure_ascii=False), encoding="utf-8")

# ---- 100 test questions, written by people (OpenTriviaQA, CC BY-SA 4.0)
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
bagw = lambda q: {w for w in norm(q).split() if len(w) > 3 and w not in ('what', 'which', 'does', 'name', 'called', 'that', 'type')}
seen = {norm(json.loads(l)["question"]) for f in ("train", "holdout") for l in open(ROOT / "gym" / f"{f}.jsonl", encoding="utf-8")}
TOPIC = {"physics": r"physic|force|energy|gravity|electric|magnet|light|sound|atom|nuclear|temperature|pressure|speed|newton|einstein|wave|radiat|voltage", "chemistry": r"chemi|element|metal|acid|gas\b|gases|molecul|compound|periodic|carbon|oxygen|hydrogen|mineral",
         "biology": r"cell|blood|bone|muscle|organ\b|species|plant|gene|dna|animal|insect|bird|mammal|body|heart|brain|bacteri|photosynth|evolution|vitamin", "space": r"planet|moon|star\b|stars|sun\b|galaxy|comet|solar|orbit|astronom|space", "math": r"number|math|geometr|triangle|angle|algebra|prime|theorem|equation|polygon",
         "earth": r"rock|volcan|earthquake|ocean|layer|atmospher|cloud|geolog|continent|weather|climate|glacier", "technology": r"comput|internet|software|program|engine|invent|machine|telephone|device|processor|operating system|language"}
pool = {t: [] for t in TOPIC}
for f in ("science-technology", "animals"):
    for block in re.split(r"\n\s*\n", open(f"{otq}/categories/{f}", encoding="utf-8", errors="replace").read()):
        m = re.match(r"#Q (.+?)\n\^ (.+?)\n(.*)", block.strip(), re.S)
        if not m:
            continue
        q, a = re.sub(r"\s+", " ", m[1]).strip(), m[2].strip(); low = q.lower()
        ask = re.match(r"(?:what|which|who|when|where|how (?:many|long|far|fast)|in (?:what|which)|at what|the study of)\b", low)
        if not ask or "?" not in q or len(q.split()) not in range(5, 22) or re.search(r"\b(?:these|following|this|below|listed|not|except|picture|song|film|movie|band|tv|none|you|your)\b", low) or not 2 < len(a) < 32 or len(a.split()) > 4 or norm(a) in norm(q) or a.lower() in ("true", "false", "all of these", "none of these", "yes", "no") or norm(q) in seen or re.search(r"\bof these\b|\band\b", a.lower()) or not a.isascii():
            continue
        if re.search(r"actor|\bcar\b|book|author|messag|slang|\bhat\b|sweets|airline|\bmeal|pilot|word|time zone|alchem|usb|fable|name of the (?:dog|cat|first dog)|breed|marijuana|believ|early greeks|endangered species list|main internet|green board|art term|trisect|programming environment|father of|baby chinch|density on earth|equation y|according|company|founder|game|record|which of the|mythol|president|popular|associate|e made in|constant e|spanish|french|german|latin|city|state\b|show their parents|legavaan|penguin|horse|cost|price|bible|in-flight|lighter|blender|building|giant|girls name|cooking|venomous on the planet|terrestrial organism", low) or a.lower() in ("none", "nowhere", "mouse", "tail", "plants", "keep in touch", "no one", "nothing", "nobody"):
            continue                                       # jokes, entertainment and questions that are not about science
        if any(norm(a) == norm(x) and len(bagw(q) & bagw(y)) >= 2 for v in pool.values() for y, x in v):
            continue                                       # the same question in other words
        t = next((t for t, p in TOPIC.items() if re.search(p, low)), None)
        if t:
            pool[t].append((q, a)); seen.add(norm(q))
g = random.Random(2026); out = []; print({t: len(v) for t, v in pool.items()})
for t, v in pool.items():
    g.shuffle(v)
want = {"physics": 17, "chemistry": 17, "biology": 18, "space": 14, "math": 10, "earth": 10, "technology": 14}
for t, n in want.items():
    out += [(t, *x) for x in pool[t][:n]]
rest = [(t, *x) for t, v in pool.items() for x in v[want[t]:]]; g.shuffle(rest); out += rest[:100 - len(out)]
with open(ROOT / "gym" / "science.jsonl", "w", encoding="utf-8") as f:
    for i, (t, q, a) in enumerate(out):
        f.write(json.dumps({"id": f"s{i}", "question": q, "answer": [a], "topic": t}, ensure_ascii=False) + "\n")
(ROOT / "gym" / "SCIENCE_SOURCE.md").write_text("science.jsonl: 100 questions from OpenTriviaQA (https://github.com/uberspot/OpenTriviaQA), written by its contributors, CC BY-SA 4.0; chosen by rule, unchanged. Only for testing: never used for training.\n", encoding="utf-8")
print(len(elements), "elements", len(constants), "constants", len(out), "questions")
