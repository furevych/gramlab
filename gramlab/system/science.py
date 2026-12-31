"""Science facts as data: elements, constants, planets (bundled, work without internet), languages, programming languages and
formulas (Wikidata). Exact values are read from the table, never from a sentence; a question is taken only when all of it is understood.
"""
import json, re, time, urllib.parse
from pathlib import Path

FACTS = Path(__file__).resolve().parent / "data" / "science" / "facts.json"
SPARQL = "https://query.wikidata.org/sparql?format=json&query="
SUP, SUB = str.maketrans("0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ"), str.maketrans("0123456789+-=()aehijklmnoprstuvx", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ")

# ------------------------------------------------------------------ formulas: TeX to a line a person can read
WORDS = {**{g: c for g, c in zip("alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu nu xi pi varpi rho varrho sigma varsigma tau upsilon phi varphi chi psi omega".split(), "α β γ δ ε ε ζ η θ θ ι κ λ μ ν ξ π π ρ ρ σ ς τ υ φ φ χ ψ ω".split())},
         **{g: c for g, c in zip("Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega".split(), "ΓΔΘΛΞΠΣΥΦΨΩ")},
         "cdot": "·", "times": "×", "div": "÷", "pm": "±", "mp": "∓", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "neq": "≠", "ne": "≠", "approx": "≈", "equiv": "≡", "sim": "∼", "propto": "∝", "infty": "∞", "partial": "∂", "nabla": "∇",
         "sum": "∑", "prod": "∏", "int": "∫", "oint": "∮", "iint": "∬", "to": "→", "rightarrow": "→", "in": "∈", "hbar": "ℏ", "ell": "ℓ", "circ": "∘", "degree": "°", "ldots": "…", "cdots": "…", "dots": "…", "prime": "′", "perp": "⊥", "parallel": "∥", "angle": "∠",
         "langle": "⟨", "rangle": "⟩", "mid": "|", "vert": "|", "Vert": "‖", "ast": "*", "star": "⋆", "wedge": "∧", "cup": "∪", "cap": "∩", "subset": "⊂", "forall": "∀", "exists": "∃", "Re": "Re", "Im": "Im",
         **{f: f for f in "sin cos tan cot sec csc sinh cosh tanh arcsin arccos arctan ln log exp lim max min det dim arg".split()}}
HALF = {("1", "2"): "½", ("1", "3"): "⅓", ("1", "4"): "¼", ("3", "4"): "¾", ("2", "3"): "⅔"}
PLAIN = {"mathrm", "text", "textrm", "mathbf", "mathit", "boldsymbol", "bf", "rm", "operatorname", "mathcal", "mathsf", "textstyle", "displaystyle", "mathbb", "textbf", "bold", "mbox"}
MARK = {"vec": "\u20d7", "hat": "\u0302", "bar": "\u0304", "overline": "\u0304", "dot": "\u0307", "ddot": "\u0308", "tilde": "\u0303", "mathbf": "", "widehat": "\u0302"}


def readable(tex):
    """One line of text, or None when any part of it is not understood: a formula is shown whole or not at all."""
    s, i = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg|,|;|:|!|quad|qquad|limits|nolimits)(?![a-zA-Z])|\\ |~|&", " ", tex.strip()), 0
    class No(Exception): pass

    def group():
        """the next argument: {...} or one sign"""
        nonlocal i
        while i < len(s) and s[i] == " ": i += 1
        if i >= len(s): raise No
        if s[i] == "{":
            i += 1; r = run("}"); i += 1; return r
        if s[i] == "\\": return command()
        i += 1; return s[i - 1]

    END = r"[₀-₉ₐ-ₜ⁰-⁹¹²³⁺⁻ⁿⁱ′\u0300-\u036f\u20d0-\u20ff]*"
    def wrap(x): return x if re.fullmatch(rf"(?:[\d.]+|[^\W\d_]{END}|[A-Za-z]_\w)|\([^()]*\)", x) else f"({x})"     # one number, one letter with its marks, or brackets

    def command():
        nonlocal i
        m = re.match(r"\\([a-zA-Z]+)\*?|\\([{}|%$#_])", s[i:])
        if not m: raise No
        i += m.end(); w = m[1]
        if not w: return "‖" if m[2] == "|" else m[2]
        if w in ("frac", "dfrac", "tfrac"):
            a, b = group().strip(), group().strip(); return HALF.get((a, b)) or f"⟦{wrap(a)}/{wrap(b)}⟧"
        if w == "sqrt":
            n = ""
            if s[i:i + 1] == "[":
                j = s.index("]", i); n = s[i + 1:j].translate(SUP); i = j + 1
            return f"{n}√{wrap(group().strip())}"
        if w in MARK and w != "mathbf":
            x = group().strip(); return x + MARK[w] if len(x) == 1 else (_ for _ in ()).throw(No())
        if w in PLAIN: return group() if i < len(s) and s[i:].lstrip()[:1] == "{" else ""
        if w in WORDS: return WORDS[w] + (" " if len(WORDS[w]) > 1 else "")
        raise No

    def run(end):
        nonlocal i; out = ""
        while i < len(s) and s[i] != end:
            c = s[i]
            if c == "\\":
                x = command(); out += (" " if re.match(r"[a-z]{2,}", x) and x.strip() in WORDS and re.search(r"[\w)]$", out) else "") + x      # k ln W, not kln W
            elif c in "^_":
                i += 1; x = group().strip(); t = SUP if c == "^" else SUB
                if x in ("′", "∘", "°"): out += "°" if x != "′" else x
                elif x and all(ord(k) in t for k in x): out += x.translate(t)
                else: out += c + (x if len(x) == 1 else f"({x})")
            elif c == "{":
                i += 1; out += run("}"); i += 1
            elif c == "}": raise No
            else:
                out += c; i += 1
        if end and i >= len(s): raise No
        return out
    def settle(x):
        """a fraction next to a factor is put in brackets: (1/3)mv, not 1/3mv"""
        while "⟦" in x:
            m = re.search(r"⟦([^⟦⟧]*)⟧", x)
            if not m: raise No
            a, b = x[:m.start()].rstrip(), x[m.end():].lstrip(); free = (not a or (m[1][0] == "(" and a[-1] != "/") or a[-1] in "=≈≤≥≠≡∝→+-±∓(,|⟦√" or a[-1] in "∑∫") and (not b or b[0] in "=≈≤≥≠≡∝→+-±∓),|⟧")
            x = x[:m.start()] + (m[1] if free and not a.endswith("√") else f"({m[1]})") + x[m.end():]
        return x
    try:
        r = re.sub(r"\s+", " ", settle(run(""))).strip(" .,;")
    except (No, ValueError, IndexError, RecursionError):
        return None
    r = re.sub(r"\s*(=|≈|≤|≥|≠|≡|∝|→)\s*", r" \1 ", r); return re.sub(r"\s+", " ", r).strip() if r and "\\" not in r else None


ACCENT = {"→": "vec", "⃗": "vec", "^": "hat", "ˆ": "hat", "¯": "bar", "‾": "bar", "ˉ": "bar", "˙": "dot", "¨": "ddot", "~": "tilde", "˜": "tilde"}
SILENT = "\u2061\u2062\u2063\u2064\u200b\ufe00"                     # signs that are not shown: 'function of', 'times' left out


def tex_of_mathml(v):
    """The same formula as TeX. '' when it holds something that does not fit on one line (tables) or is not known."""
    import unicodedata, xml.etree.ElementTree as ET
    if "<!" in v: return ""
    class No(Exception): pass
    tag = lambda e: e.tag.rsplit("}", 1)[-1]
    plain = lambda e: re.sub("[\U0001d400-\U0001d7ff]", lambda m: unicodedata.normalize("NFKC", m[0]), "".join(e.itertext())).translate({ord(c): None for c in SILENT}).strip()     # bold and slanted letters become plain ones
    def many(E): return "".join(conv(e) for e in E)
    def conv(e):
        t, K = tag(e), list(e)
        if t in ("math", "mrow", "mstyle", "mpadded"): return many(K)
        if t == "mspace": return " "
        if t in ("mi", "mn", "mo", "mtext"):
            x = plain(e)
            if not x: return " " if t == "mtext" else ""
            if re.search(r"[\\_&~^#$]", x): raise No
            x = re.sub(r"([{}%])", r"\\\1", x)
            if t == "mtext": return "\\text{" + re.sub(r"\s+", " ", x) + "} "
            if t == "mo" and re.fullmatch(r"[A-Za-z ]+", x) or t == "mi" and len(x) > 1 and x.isascii() and x.isalpha():
                return "\\" + x + " " if x in WORDS else "\\mathrm{" + x + "} "
            return "·" if x == "⋅" else x
        if t == "msqrt": return "\\sqrt{" + many(K) + "}"
        if t == "mroot" and len(K) == 2 and re.fullmatch(r"[\dn]+", plain(K[1])): return "\\sqrt[" + plain(K[1]) + "]{" + conv(K[0]) + "}"
        if t == "mfrac" and len(K) == 2:
            if e.get("linethickness") in ("0", "0px", "0.0"): raise No          # a binomial, not a fraction
            return "\\frac{" + conv(K[0]) + "}{" + conv(K[1]) + "}"
        if t == "mover" and len(K) == 2 and plain(K[1]) in ACCENT: return "\\" + ACCENT[plain(K[1])] + "{" + conv(K[0]) + "}"
        if t in ("msub", "msup", "msubsup", "munder", "munderover"):
            if t.startswith("mund") and plain(K[0]) not in ("∑", "∏", "∫", "∬", "∮", "lim", "max", "min", "sup", "inf", "⋃", "⋂"): raise No
            base = conv(K[0]); marks = {"msub": "_", "munder": "_", "msup": "^"}.get(t, "_^")
            if len(K) != len(marks) + 1: raise No
            return base + "".join(m + "{" + conv(k) + "}" for m, k in zip(marks, K[1:]) if plain(k))
        raise No
    try:
        return conv(ET.fromstring(v)).strip()
    except (No, ET.ParseError, IndexError, RecursionError):
        return ""


def tex_of(v):
    """Wikidata sends a formula as MathML, with or without the TeX inside, or as TeX"""
    import html
    m = re.search(r"<annotation[^>]*x-tex[^>]*>(.*?)</annotation>", v, re.S)
    t = html.unescape(m[1]) if m else tex_of_mathml(v.strip()) if v.lstrip().startswith("<") else v
    t = t.strip(); m = re.fullmatch(r"\{\\(?:displaystyle|textstyle)\s*(.*)\}", t, re.S); return (m[1] if m else t).strip()


# ------------------------------------------------------------------ the collector
Q = {
    "languages": 'SELECT ?l ?ll ?famL WHERE { ?l wdt:P218 ?code ; rdfs:label ?ll . FILTER(LANG(?ll)="en") OPTIONAL { ?l wdt:P279 ?fam . ?fam rdfs:label ?famL . FILTER(LANG(?famL)="en") } }',
    "scripts": 'SELECT ?l ?sysL WHERE { ?l wdt:P218 ?code ; wdt:P282 ?sys . ?sys rdfs:label ?sysL . FILTER(LANG(?sysL)="en") }',
    "speakers": 'SELECT ?l ?n ?when ?partL WHERE { ?l wdt:P218 ?code ; p:P1098 ?s . ?s ps:P1098 ?n ; wikibase:rank ?r . FILTER(?r != wikibase:DeprecatedRank) OPTIONAL { ?s pq:P585 ?when } OPTIONAL { ?s pq:P518 ?part . ?part rdfs:label ?partL . FILTER(LANG(?partL)="en") } }',
    "programs": 'SELECT ?p ?pl ?when ?whoL WHERE { ?p wdt:P31/wdt:P279* wd:Q9143 ; wikibase:sitelinks ?k ; rdfs:label ?pl . FILTER(?k > 4) FILTER(LANG(?pl)="en") OPTIONAL { ?p wdt:P571 ?when } OPTIONAL { ?p wdt:P287|wdt:P178 ?who . ?who rdfs:label ?whoL . FILTER(LANG(?whoL)="en") } }',
    "formulas": 'SELECT ?f ?fl ?tex ?k WHERE { ?f wdt:P2534 ?tex ; wikibase:sitelinks ?k ; rdfs:label ?fl . FILTER(?k > 7) FILTER(LANG(?fl)="en") }',
    "symbols": 'SELECT ?f ?sym ?mL WHERE { ?f wdt:P2534 ?x ; wikibase:sitelinks ?k ; p:P7235 ?s . FILTER(?k > 7) ?s ps:P7235 ?sym ; pq:P9758 ?m . ?m rdfs:label ?mL . FILTER(LANG(?mL)="en") }'}


def collect_science(b, get=None, pause=95):
    from .datasets import get as fetch
    slow = {} if get else {"tries": 2, "whole": 300}; get = get or fetch; F = json.loads(FACTS.read_text(encoding="utf-8")); missing = []
    b.table("elements", [("number", "integer"), ("symbol", "text"), ("name", "text"), ("weight", "real"), ("period", "integer"), ("group_no", "integer"), ("series", "text"), ("density", "real"), ("electronegativity", "real"), ("configuration", "text"), ("discovery_year", "integer"), ("discoverers", "text"),
        ("radioactive", "integer"), ("form", "text"), ("melting_k", "real"), ("boiling_k", "real"), ("sublimes", "integer")], F["elements"], "density in g/cm3; temperatures in kelvin; 'form' is the variety the temperatures are for", key=["symbol"])
    b.table("constants", [("name", "text"), ("value", "real"), ("unit", "text"), ("uncertainty", "real")], F["constants"], "CODATA 2022; an uncertainty of 0 means exact, or rounded from exact values", key=["name"])
    b.table("planets", [("name", "text")] + [(x, "real") for x in F["planet_columns"]], [[k, *v] for k, v in F["planets"].items()], "NASA; also the Moon and Pluto; a negative rotation runs backwards", key=["name"])
    b.check("118 elements", b.one("select count(*) from elements") == 118); b.between("iron melts at, kelvin", b.one("select melting_k from elements where symbol='Fe'"), 1805, 1815)
    b.check("speed of light", b.one("select value from constants where name='speed of light in vacuum'") == 299792458)
    kept = None if fetch is not get else Path(b.path).parent / "answers"                 # Wikidata allows about one request a minute: what has come is kept, so the next try asks only for the rest
    def ask(name):
        f = kept and kept / f"{name}.json"
        if f and f.exists() and time.time() - f.stat().st_mtime < 60 * 86400:
            return json.loads(f.read_text(encoding="utf-8"))
        b.say("reading: " + name)
        try:
            R = [{k: v["value"] for k, v in r.items()} for r in json.loads(get(SPARQL + urllib.parse.quote(Q[name]), **slow))["results"]["bindings"]]
            if f and R:
                kept.mkdir(exist_ok=True); f.write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")
            return R
        except Exception as e:
            m = re.search(r"\(([^()]*(?:\([^()]*\))?[^()]*)\)\s*$", str(e)); missing.append(f"{name} ({(m[1] if m else str(e))[:70]})"); return []
        finally:
            time.sleep(pause)
    L = {}
    for r in ask("languages"):
        x = L.setdefault(r["l"], {"name": r["ll"], "family": set(), "script": set(), "speakers": set()})
        if r.get("famL"): x["family"].add(r["famL"])
    for r in ask("scripts") if L else []:
        if r["l"] in L: L[r["l"]]["script"].add(r["sysL"])
    for r in ask("speakers") if L else []:
        if r["l"] in L: L[r["l"]]["speakers"].add((float(r["n"]), (r.get("when") or "")[:4], r.get("partL") or ""))
    names = {}
    for u, x in L.items():
        names.setdefault(x["name"], x)                          # two items with one name (rare): the first is kept
    b.table("languages", [("name", "text"), ("family", "text"), ("script", "text")], [(n, ", ".join(sorted(x["family"])) or None, ", ".join(sorted(x["script"])) or None) for n, x in sorted(names.items())], "languages with a two-letter code", key=["name"])
    b.table("speakers", [("name", "text"), ("people", "real"), ("year", "text"), ("who", "text")], sorted((n, *s) for n, x in names.items() for s in x["speakers"]), "every stated number, with its year and whom it counts")
    P = {}
    for r in ask("programs"):
        x = P.setdefault(r["p"], {"name": r["pl"], "year": set(), "who": set()})
        if r.get("when"): x["year"].add(r["when"][:4])
        if r.get("whoL"): x["who"].add(r["whoL"])
    prog = {}
    for x in P.values():
        prog.setdefault(x["name"].lower(), (x["name"], min(x["year"]) if x["year"] else None, ", ".join(sorted(x["who"])) or None))
    b.table("programming_languages", [("name", "text"), ("year", "text"), ("made_by", "text")], sorted(prog.values()), "first year and makers", key=["name"])
    sym = {}
    for r in ask("symbols"):
        t = readable(tex_of(r["sym"]))
        if t: sym.setdefault(r["f"], {}).setdefault(t, r["mL"])
    form, odd = {}, 0
    for r in ask("formulas"):
        t = tex_of(r["tex"]); line = readable(t); odd += line is None
        if line and re.search(r"[=≈≤≥≡∝→]", line) and len(line) <= 160:
            k = r["fl"].lower(); old = form.get(k); new = (r["fl"], line, t, "; ".join(f"{a}: {m}" for a, m in sorted(sym.get(r["f"], {}).items())) or None, r["f"])
            if old is None or (bool(new[3]), -len(line)) > (bool(old[3]), -len(old[1])): form[k] = new
    b.table("formulas", [("name", "text"), ("formula", "text"), ("tex", "text"), ("symbols", "text"), ("page", "text")], sorted(form.values()), "shown whole or not at all; 'symbols' says what the letters mean, where the source says so", key=["name"])
    if not any(m.startswith("languages") for m in missing): b.between("languages", len(names), 120, 400)
    if not any(m.startswith("programs") for m in missing): b.between("programming languages", len(prog), 150, 5000)
    if not any(m.startswith("formulas") for m in missing): b.between("formulas", len(form), 150, 20000)
    return {"version": time.strftime("%Y-%m-%d"), "notes": (f"Not available this time: {'; '.join(missing)}. " if missing else "") + (f"{odd} formulas were left out because a part of them could not be written in a line. " if odd else "") + "Languages, programming languages and formulas are written by volunteers (Wikidata)."}


RECIPES = {"science-facts": {"title": "Science facts and formulas", "topic": "science", "run": collect_science, "about": "Chemical elements, physical constants, planets, languages, programming languages, and formulas with the meaning of their symbols.",
    "licence": "Public domain (NASA, NIST), CC0 (Wikidata), MIT (mendeleev)", "licence_url": "https://www.wikidata.org/wiki/Wikidata:Licensing", "source": "NIST CODATA 2022, NASA, mendeleev, Wikidata", "source_url": "https://physics.nist.gov/cuu/Constants/",
    "examples": [("Metals by melting point, °C", "select name, round(melting_k-273.15,1) as celsius from elements where series like '%metal%' and melting_k is not null order by 2 desc limit 20"),
                 ("Planets by number of moons", "select name, cast(moons as int) as moons from planets order by 2 desc"), ("Formulas about energy", "select name, formula, symbols from formulas where name like '%energy%'")]}}


# ------------------------------------------------------------------ answers in the chat
CONST = {"speed of light": "speed of light in vacuum", "planck constant": "Planck constant", "plancks constant": "Planck constant", "reduced planck constant": "reduced Planck constant", "gravitational constant": "Newtonian constant of gravitation", "newtons gravitational constant": "Newtonian constant of gravitation",
    "universal gravitational constant": "Newtonian constant of gravitation", "big g": "Newtonian constant of gravitation", "avogadro number": "Avogadro constant", "avogadros number": "Avogadro constant", "avogadro constant": "Avogadro constant", "avogadros constant": "Avogadro constant", "boltzmann constant": "Boltzmann constant", "boltzmanns constant": "Boltzmann constant",
    "gas constant": "molar gas constant", "ideal gas constant": "molar gas constant", "universal gas constant": "molar gas constant", "elementary charge": "elementary charge", "charge of an electron": "elementary charge", "electron charge": "elementary charge", "charge of the electron": "elementary charge", "mass of an electron": "electron mass", "mass of the electron": "electron mass",
    "mass of a proton": "proton mass", "mass of the proton": "proton mass", "mass of a neutron": "neutron mass", "mass of the neutron": "neutron mass", "standard gravity": "standard acceleration of gravity", "stefan boltzmann constant": "Stefan-Boltzmann constant", "stefan-boltzmann constant": "Stefan-Boltzmann constant", "permittivity of free space": "vacuum electric permittivity", "vacuum permittivity": "vacuum electric permittivity",
    "permeability of free space": "vacuum mag. permeability", "vacuum permeability": "vacuum mag. permeability", "fine structure constant": "fine-structure constant", "atmospheric pressure": "standard atmosphere", "wien constant": "Wien wavelength displacement law constant", "atomic mass unit": "atomic mass constant"}
ELEM = [(r"atomic number|number of protons", "number"), (r"(?:atomic|molar) (?:mass|weight)|relative atomic mass", "weight"), (r"(?:chemical |element )?symbol", "symbol"), (r"melting (?:point|temperature)", "melting_k"), (r"boiling (?:point|temperature)", "boiling_k"), (r"density", "density"),
        (r"electronegativity", "electronegativity"), (r"electron(?:ic)? configuration", "configuration"), (r"group", "group_no"), (r"period", "period")]
PLAN = [(r"mass|weight", "mass_1e24_kg"), (r"diameter|size", "diameter_km"), (r"radius", "radius"), (r"density", "density_kg_m3"), (r"(?:surface )?gravity|gravitational acceleration", "gravity_m_s2"), (r"escape velocity", "escape_velocity_km_s"), (r"(?:length of (?:a |the )?|solar )?day(?: length)?", "day_hours"),
        (r"rotation(?:al)? period", "rotation_hours"), (r"distance (?:from|to) (?:the )?sun", "distance_from_sun_million_km"), (r"(?:length of (?:a |the )?)?year(?: length)?|orbital period", "year_days"), (r"(?:average |mean |surface )*temperature", "temperature_c"), (r"moons|number of moons|natural satellites", "moons"), (r"rings", "rings")]
KNOWN = {"python", "javascript", "typescript", "php", "perl", "kotlin", "haskell", "fortran", "cobol", "c++", "c#", "java", "matlab", "sql", "objective-c", "erlang", "clojure", "lua", "prolog", "smalltalk", "pascal"}
WHAT = r"(?:(?:what|which) (?:is|was|are) |what's |whats |tell me |give me |show me )?(?:the |a |an )?(?:value of |exact value of )?(?:the )?"
SELF = {"elements": "NIST and mendeleev 1.4", "constants": "CODATA 2022 (NIST)", "planets": "NASA Planetary Fact Sheet, read 2026-12-28", "wiki": "Wikidata"}


def sci(v, digits=None):
    s = f"{v:.{digits}g}" if digits else repr(float(v)); m = re.fullmatch(r"(-?[\d.]+)e([+-]\d+)", s)
    if not m and v and not 1e-3 <= abs(v) < 1e7 and not (digits is None and float(v).is_integer() and abs(v) < 1e9): m = re.fullmatch(r"(-?[\d.]+)e([+-]\d+)", f"{v:.{digits or 12}e}")
    if m:
        a = m[1].rstrip("0").rstrip(".") if "." in m[1] else m[1]; return (f"{a} × " if a != "1" else "") + "10" + str(int(m[2])).translate(SUP)
    return f"{int(v):,}" if float(v).is_integer() else f"{float(s):,}" if abs(v) >= 1000 else s


def unit(u):
    return re.sub(r"\^(-?\d+)", lambda m: m[1].translate(SUP), u).replace(" ", "·")


def shells(v):
    """'[Ar] 3d6 4s' -> '[Ar] 3d⁶ 4s¹'"""
    return re.sub(r"([spdf])(\d+)", lambda m: m[1] + m[2].translate(SUP), re.sub(r"([spdf])(?=\s|$)", r"\g<1>1", v))


def degrees(k):
    c = k - 273.15; r = lambda x: "0" if abs(x) < .05 else f"{x:,.0f}" if abs(x) >= 1000 else f"{x:,.1f}".rstrip("0").rstrip(".") if "." in f"{x:,.1f}" else f"{x:,.1f}"; return f"{r(c)} °C ({r(c * 9 / 5 + 32)} °F, {r(k)} K)"


def answer(T, q):
    """q: lower case, without the question mark. → (text, title, why, 'science') or None"""
    N = "science-facts"; q = re.sub(r"\bplease\b|\s+", " ", q).strip()
    def out(text, title, src): T.subject = title; return text, title, SELF[src], "science"
    cols = lambda t: T.lookup("sci-" + t, N, lambda: {r[0].lower() if t != "elements" else r[2].lower(): r for r in T.rows(N, f"select * from {t}")})
    E, P = cols("elements"), cols("planets")
    alias = {"aluminum": "aluminium", "sulphur": "sulfur", "caesium": "cesium", "quicksilver": "mercury"}
    def el(x):
        x = re.sub(r"^(?:the |an? )?(?:chemical )?(?:element |metal )?(?:the )?", "", x.strip()); x = re.sub(r" (?:atom|metal|element)$", "", x); x = {**alias, **{v: k for k, v in alias.items()}}.get(x, x) if x not in E else x; return E.get(x)
    planet = lambda x: P.get(re.sub(r"^(?:the )?(?:dwarf )?(?:planet )?(?:the )?", "", x.strip()))
    name = lambda p: "the Moon" if p[0] == "Moon" else p[0]

    def say_el(e, c):
        n = e[2]; al = f" ({e[13]})" if e[13] and c in ("melting_k", "boiling_k", "density") else ""
        i = ["number", "symbol", "name", "weight", "period", "group_no", "series", "density", "electronegativity", "configuration", "discovery_year", "discoverers", "radioactive", "form", "melting_k", "boiling_k", "sublimes"].index(c); v = e[i]
        if c == "melting_k" and e[16] and not (v and e[13]) : return f"{n}{al} does not melt at normal pressure: it turns straight into gas at {degrees(e[15])}." if e[15] else None
        if v is None: return None
        return {"number": lambda: f"The atomic number of {n.lower()} is {v}: every atom has {v} proton{'s' * (v != 1)}.", "weight": lambda: f"The atomic mass of {n.lower()} is {v:g} u ({v:g} grams per mole).", "symbol": lambda: f"The symbol of {n.lower()} is {v}.", "density": lambda: f"The density of {n.lower()}{al} is {sci(v, 4)} g/cm³" + (" (as a gas)." if v < .02 else "."),
                "electronegativity": lambda: f"The electronegativity of {n.lower()} is {v:g} (Pauling scale).", "configuration": lambda: f"The electron configuration of {n.lower()} is {shells(v)}.", "group_no": lambda: f"{n} is in group {v}.", "period": lambda: f"{n} is in period {v}.",
                "melting_k": lambda: f"{n}{al} melts at {degrees(v)}.", "boiling_k": lambda: f"{n}{al} " + ("turns straight into gas" if e[16] else "boils") + f" at {degrees(v)}."}[c]()

    def say_pl(p, c):
        F = T.lookup("sci-pcols", N, lambda: [r[1] for r in T.rows(N, "pragma table_info(planets)")]); g = lambda k: p[F.index(k)]; n = name(p); cap = n[0].upper() + n[1:]
        if c == "radius": return f"The radius of {n} is {g('diameter_km') / 2:,.0f} km at the equator."
        v = g(c)
        if v is None: return None
        days = lambda h: f"{h:,g} hours" + (f" ({h / 24:,.1f} Earth days)" if h > 48 else "")
        return {"mass_1e24_kg": lambda: f"The mass of {n} is {sci(v * 1e24, 4)} kg" + (f", {v / 5.97:.3g} times the mass of Earth." if n != "Earth" else "."), "diameter_km": lambda: f"The diameter of {n} is {v:,.0f} km" + (f", {v / 12756:.3g} times that of Earth." if n != "Earth" else "."), "density_kg_m3": lambda: f"The mean density of {n} is {v:,.0f} kg/m³.",
                "gravity_m_s2": lambda: f"Gravity on {n} is {v:g} m/s²" + (f", {v / 9.8:.2g} times that of Earth." if n != "Earth" else "."), "escape_velocity_km_s": lambda: f"The escape velocity of {n} is {v:g} km/s.", "day_hours": lambda: f"A day on {n}, from noon to noon, lasts {days(v)}.", "rotation_hours": lambda: f"{cap} turns once in {days(abs(v))}" + (", backwards." if v < 0 else "."),
                "distance_from_sun_million_km": lambda: f"{cap} is on average {v:,g} million km from the Sun.", "year_days": lambda: f"{cap} goes once around {'the Earth' if p[0] == 'Moon' else 'the Sun'} in {v:,g} Earth days" + (f" ({v / 365.25:,.1f} years)." if v > 500 else "."), "temperature_c": lambda: f"The mean temperature of {n} is {v:g} °C ({v * 9 / 5 + 32:g} °F).",
                "moons": lambda: f"{cap} has {'no moons' if not v else 'one moon' if v == 1 else f'{v:.0f} moons'}.", "rings": lambda: f"{cap} has {'rings' if v else 'no rings'}."}[c]()

    # planets and elements
    ask = []                                                                    # (kind of value among elements, among planets, about whom)
    for table, kind in ((ELEM, 0), (PLAN, 1)):
        for pat, c in table:
            m = re.fullmatch(rf"{WHAT}(?:{pat}) (?:of|for|on|does|is) (.+?)(?: have| in)?", q) or re.fullmatch(rf"{WHAT}(.+?) (?:{pat})", q) or (kind == 0 and c in ("group_no", "period") and re.fullmatch(rf"(?:what|which) (?:{pat}) is (.+?) in", q)) or (c == "number" and re.fullmatch(r"how many protons (?:does|do|are in|are there in) (.+?)(?: have)?", q))
            if m: ask.append((kind, c, m[1]))
    for pat, kind, c in ((r"(?:at what temperature|when) (?:does|do) (.+?) melt", 0, "melting_k"), (r"(?:at what temperature|when) (?:does|do) (.+?) boil", 0, "boiling_k"), (r"how many moons (?:does|do) (.+?) have|how many moons (?:are )?(?:orbit|around|orbiting) (.+)", 1, "moons"), (r"how (?:big|large|wide) is (.+)", 1, "diameter_km"), (r"how heavy is (.+)|how much does (.+) weigh", 1, "mass_1e24_kg"),
            (r"how far (?:away )?is (.+?) from the sun", 1, "distance_from_sun_million_km"), (r"how long is (?:a|one|1) day (?:on|in) (.+)", 1, "day_hours"), (r"how long is (?:a|one|1|the) year (?:on|in) (.+)|how long does it take (?:for )?(.+?) to (?:orbit|go around|complete one orbit around) the sun(?: once)?", 1, "year_days"), (r"how (?:hot|cold|warm) is (?:it on )?(.+)", 1, "temperature_c"), (r"does (.+?) have rings", 1, "rings"),
            (r"how strong is gravity on (.+)", 1, "gravity_m_s2")):
        m = re.fullmatch(pat, q)
        if m: ask.append((kind, c, next(x for x in m.groups() if x)))
    said = []
    for kind, c, who in ask:
        x = planet(who) if kind else el(who); t = x and (say_pl(x, c) if kind else say_el(x, c))
        if t and t not in [s[0] for s in said]: said.append((t, "Mercury (planet)" if kind and x[0] == "Mercury" else x[0] if kind else x[2], "planets" if kind else "elements"))
    if said:
        if len(said) > 1 and {s[2] for s in said} == {"planets", "elements"}:           # Mercury is a planet and a metal: both, named
            a = [s for s in said if s[2] == "elements"][0]; p = [s for s in said if s[2] == "planets"][0]; return out(f"The element: {a[0]}\nThe planet: {p[0]}", a[1], "elements")
        return out(*said[0])
    m = re.fullmatch(r"(?:what|which)(?: chemical)? element (?:has|is|have)(?: the)?(?: an?)?(?: (atomic number|(?:chemical )?symbol))? (?:of )?([a-z]{1,2}|\d{1,3})|what does ([a-z]{1,2}) stand for (?:in|on) the periodic table", q)
    if m:
        v = m[2] or m[3]; e = next((e for e in E.values() if e[1].lower() == v or str(e[0]) == v), None)
        if e and (m[1] or m[3] or not v.isdigit()): return out(f"{e[2]} (symbol {e[1]}, atomic number {e[0]}).", e[2], "elements")
    m = re.fullmatch(r"(who discovered|when was|what year was|in what year was|in which year was) (.+?)(?: first)?(?: discovered)?", q)
    e = el(m[2]) if m and (m[1].startswith("who") or q.endswith("discovered")) else None
    if e:
        if e[11].lower().startswith("known"): return out(f"{e[2]} has been known since ancient times; no discoverer is recorded.", e[2], "elements")
        if e[11] or e[10]: return out(f"{e[2]} was discovered" + (f" in {e[10]}" if e[10] else "") + (f" by {e[11]}" if e[11] else "") + ".", e[2], "elements")
    m = re.fullmatch(r"(?:what|which) (?:is the |planet is (?:the )?|planet has the |is )?(largest|biggest|smallest|hottest|coldest|heaviest|closest|nearest|farthest|furthest|most|fewest)(?: (moons))?(?: planet)?(?: (?:to|from) the sun)?(?: (?:in|of) (?:the|our) solar system)?", q)
    if m and ("planet" in q) and (m[1] not in ("most", "fewest") or m[2]) and (m[1] not in ("closest", "nearest", "farthest", "furthest") or "sun" in q):
        c, hi = {"largest": ("diameter_km", 1), "biggest": ("diameter_km", 1), "smallest": ("diameter_km", 0), "hottest": ("temperature_c", 1), "coldest": ("temperature_c", 0), "heaviest": ("mass_1e24_kg", 1), "closest": ("distance_from_sun_million_km", 0), "nearest": ("distance_from_sun_million_km", 0), "farthest": ("distance_from_sun_million_km", 1), "furthest": ("distance_from_sun_million_km", 1), "most": ("moons", 1)}.get(m[1], (None, 0))
        if c:
            r = T.rows(N, f"select name from planets where name not in ('Moon','Pluto') order by {c} {'desc' if hi else 'asc'} limit 1")[0][0]; return out(f"{r}. {say_pl(P[r.lower()], c)}", r, "planets")

    # constants
    m = re.fullmatch(WHAT + r"(.+?)(?: constant value| value| in (?:a )?vacuum)?", q) or None
    k = m and m[1].replace("'", ""); C = T.lookup("sci-const", N, lambda: {r[0].lower(): r for r in T.rows(N, "select * from constants")})
    r = k and C.get(CONST.get(k, k).lower())
    if r and (k in CONST or "constant" in k or re.search(r"\b(?:mass|radius|magneton|charge)\b", k)):
        return out(f"{r[0][0].upper() + r[0][1:]}: {sci(r[1])}" + (f" {unit(r[2])}" if r[2] else "") + (" (exact)." if not r[3] and r[0] in ("speed of light in vacuum", "Planck constant", "elementary charge", "Boltzmann constant", "Avogadro constant", "standard acceleration of gravity", "standard atmosphere") else f" (uncertainty {sci(r[3], 2)})." if r[3] else "."), r[0], "constants")

    # formulas
    m = re.fullmatch(WHAT + r"(?:formula|equation) (?:for|of) (?:the |a |an )?(.+)", q) or re.fullmatch(WHAT + r"(.+?) (?:formula|equation)", q)
    if m:
        X = cols("formulas"); w = m[1].strip(); r = X.get(w) or X.get(w + " formula") or X.get(w + " equation") or X.get(re.sub(r"^(?:the|an?) ", "", q.split(" is ")[-1])) or X.get(w.replace("newton second", "newton's second"))
        if r: return out(f"{r[0][0].upper() + r[0][1:]}: {r[1]}" + (f"\nSymbols: {r[3]}." if r[3] else "\nThe source does not say what the symbols mean."), r[0], "wiki")

    # languages of people, languages of computers
    m = re.fullmatch(r"how many (?:people|persons|speakers) (?:speak|does|use) (.+?)(?: have)?(?: language)?(?: in the world| worldwide)?|how many speakers (?:of|are there of) (.+)|" + WHAT + r"number of (?:.+ )?speakers of (.+)", q)
    if m:
        w = re.sub(r"^the | language$", "", next(x for x in m.groups() if x)); L = cols("languages").get(w); S = L and T.rows(N, "select people, year, who from speakers where name=? order by year desc, people desc", L[0])
        if S:
            y = S[0][1]; top = [s for s in S if s[1] == y][:2]; f = lambda s: (f"{s[0] / 1e6:,.1f}".rstrip("0").rstrip(".") + " million" if s[0] >= 1e6 else f"{s[0]:,.0f}") + (f" ({s[2]})" if s[2] else ""); return out(f"{L[0]} is spoken by about " + ", ".join(f(s) for s in top) + (f" people, as of {y}." if y else " people; the source gives no year."), L[0], "wiki")
    m = re.fullmatch(r"what (?:language )?family (?:does|is) (.+?)(?: language)?(?: belong to| in| part of)?|" + WHAT + r"(?:language )?family of (.+)", q); L = m and cols("languages").get(re.sub(r"^the | language$", "", m[1] or m[2]))
    if L and L[1]: return out(f"{L[0]} belongs to: {L[1]}.", L[0], "wiki")
    m = re.fullmatch(r"(?:what|which) (?:script|alphabet|writing system) (?:does|do|is) (.+?)(?: language)?(?: use| written in| used for)?|what is (.+) written in", q); L = m and cols("languages").get(m[1] or m[2])
    if L and L[2]: return out(f"{L[0]} is written in: {L[2]}.", L[0], "wiki")
    m = re.fullmatch(r"(who|when|what year|in what year|in which year)(?: (?:was|did|is))? (?:the )?(?:created|made|invented|designed|developed|wrote)? ?(?:the )?(.+?)(?: (?:first )?(?:created|made|invented|designed|developed|released|come out|appear))?", q)
    if m and re.search(r"\b(?:created?|made|invent(?:ed)?|designed|developed|released|come out|appear)\b", q):
        w = re.sub(r"^programming language | (?:programming )?language$", "", m[2]); r = cols("programming_languages").get(w)
        if r and (w in KNOWN or "language" in q):
            if m[1] == "who" and r[2]: return out(f"{r[0]} was made by {r[2]}" + (f"; it first appeared in {r[1]}." if r[1] else "."), r[0], "wiki")
            if m[1] != "who" and r[1]: return out(f"{r[0]} first appeared in {r[1]}.", r[0], "wiki")
    return None
