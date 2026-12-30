"""Science facts: formulas in readable form, the collector on made-up Wikidata answers, and questions in the chat's words.
Run: python tests/test_science.py"""
import json, re, sys, tempfile, urllib.parse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gramlab.system import datasets as D, science as S
from gramlab.system.questions import answer_local
from gramlab.system.tables import Tables

TEX = {r"E=mc^2": "E = mc²", r"F = G \frac{m_1 m_2}{r^2}": "F = G (m₁ m₂)/r²", r"{\displaystyle \mathbf {F} =m\mathbf {a} }": "F = ma", r"x=\frac{-b\pm\sqrt{b^2-4ac}}{2a}": "x = (-b±√(b²-4ac))/(2a)", r"\Delta S = \int \frac{\delta Q}{T}": "Δ S = ∫ (δ Q)/T",
       r"A=\pi r^{2}": "A = π r²", r"PV=nRT": "PV = nRT", r"\nabla \cdot \vec{E} = \frac{\rho}{\varepsilon_0}": "∇ · E⃗ = ρ/ε₀", r"E_{\mathrm{k}}=\tfrac{1}{2}mv^2": "Eₖ = ½mv²", r"\begin{pmatrix}a\\b\end{pmatrix}": None, r"\frac{a}{": None, r"a \unknown b": None, r"e^{i\pi}+1=0": "e^(iπ)+1 = 0", r"\lambda = \frac{h}{p}": "λ = h/p", r"\sqrt[3]{x}": "³√x", r"T=2\pi\sqrt{\frac{L}{g}}": "T = 2π√(L/g)", r"s = ut + \frac{a}{5} t^2": "s = ut + (a/5) t²", r"\frac{\frac{a}{b}}{c}=d": "(a/b)/c = d", r"v_{\text{avg}} = \frac{\Delta x}{\Delta t}": "v_(avg) = (Δ x)/(Δ t)"}


# as Wikidata sent it on 2026-12-29: MathML without the TeX
R_ = lambda x: f"<mrow>{x}</mrow>"; I = lambda *x: "".join(f"<mi>{k}</mi>" for k in x); O = lambda x: f"<mo stretchy=\"false\">{x}</mo>"; N = lambda x: f"<mn>{x}</mn>"; FR = lambda a, b: f"<mrow><mfrac>{R_(a)}{R_(b)}</mfrac></mrow>"; UP = lambda a, b: f"<msup>{a}{R_(b)}</msup>"; LO = lambda a, b: f"<msub>{a}{R_(b)}</msub>"
ML = {LO(I("F"), I("D")) + O("=") + N(6) + I("&#x03C0;", "&#x03B7;", "r", "v"): "F_D = 6πηrv", I("S") + O("=") + I("k", "ln") + "<mo>&#x2061;</mo>" + I("W"): "S = k ln W", I("T") + O("=") + FR(N(1), N(2)) + I("m") + UP(I("v"), N(2)): "T = ½mv²",
      I("V") + O("=") + I("R") + O("&#x22C5;") + I("I"): "V = R·I", LO(I("v"), I("e")) + O("=") + "<msqrt>" + R_(FR(N(2) + I("G", "M"), I("r"))) + "</msqrt>": "vₑ = √((2GM)/r)", R_(I("𝒑")) + O("=") + I("m", "𝒗"): "p = mv",
      "<mover>" + I("x") + O("&#x203E;") + "</mover>" + O("=") + FR(N(1), I("n")) + "<munderover>" + O("&#x2211;") + R_(I("i") + O("=") + N(1)) + R_(I("n")) + "</munderover>" + LO(I("x"), I("i")): "x\u0304 = (1/n)∑ᵢ₌₁ⁿxᵢ",
      O("(") + '<mfrac linethickness="0">' + R_(I("n")) + R_(I("k")) + "</mfrac>" + O(")") + O("=") + N(1): None, "<mtable><mtr><mtd>" + I("a") + "</mtd></mtr></mtable>" + O("=") + N(1): None, "<mstack/>": None, "<mi>a": None}


def fake(u, tries=1):
    q = urllib.parse.unquote(u.split("query=")[1]); ml = lambda t: f'<math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>x</mi><annotation encoding="application/x-tex">{{\\displaystyle {t.replace("&", "&amp;").replace("<", "&lt;")}}}</annotation></semantics></math>'
    if "P282" in q: R = [dict(l="U", sysL="Cyrillic script"), dict(l="U", sysL="Ukrainian alphabet")]
    elif "P1098" in q: R = [dict(l="U", n="35000000", when="2019-01-01T00:00:00Z", partL="first language"), dict(l="U", n="30000000", when="2007-01-01T00:00:00Z")]
    elif "P218" in q: R = [dict(l=f"Q{i}", ll=f"Lang{i}") for i in range(130)] + [dict(l="U", ll="Ukrainian", famL="East Slavic")]
    elif "Q9143" in q: R = [dict(p=f"P{i}", pl=f"Prog{i}", when="1990-01-01T00:00:00Z") for i in range(160)] + [dict(p="Py", pl="Python", when="1991-02-20T00:00:00Z", whoL="Guido van Rossum"), dict(p="Go", pl="Go", when="2009-11-10T00:00:00Z", whoL="Rob Pike"), dict(p="Go", pl="Go", when="2009-11-10T00:00:00Z", whoL="Ken Thompson")]
    elif "P7235" in q: R = [dict(f="K", sym=ml("m"), mL="mass"), dict(f="K", sym=ml("v"), mL="speed"), dict(f="K", sym=ml(r"E_{\mathrm{k}}"), mL="kinetic energy")]
    else: R = [dict(f=f"F{i}", fl=f"law {i}", tex=ml(f"a=b^{{{i}}}"), k="9") for i in range(160)] + [dict(f="K", fl="kinetic energy", tex=ml(r"E_{\mathrm{k}}=\tfrac{1}{2}mv^2"), k="99"), dict(f="B", fl="odd matrix", tex=ml(r"\begin{pmatrix}a\end{pmatrix}=1"), k="9")]
    return json.dumps({"results": {"bindings": [{k: {"value": v} for k, v in r.items()} for r in R]}}).encode()


ASK = {"what is the atomic number of iron?": "is 26", "what is the symbol for gold": "Au", "what is gold's symbol": "Au", "at what temperature does tungsten melt?": "3,4", "what is the boiling point of nitrogen": "-195", "what is the melting point of aluminum": "660", "density of gold": "19.3", "how many protons does carbon have": "6 protons", "how many protons are in an oxygen atom": "8 protons",
       "electron configuration of iron": "3d⁶", "which element has the atomic number 79": "Gold", "what element has the symbol fe": "Iron", "what does na stand for on the periodic table": "Sodium", "who discovered oxygen": "1774", "when was helium discovered": "1895", "who discovered gold": "ancient", "atomic mass of uranium": "238", "melting point of carbon": "gas",
       "what is the density of mercury": "The planet:", "what is the atomic number of mercury": "is 80", "how many moons does mars have?": "2 moons", "how many moons does Venus have": "no moons", "how far is jupiter from the sun": "778.5", "how long is a day on venus": "2,802", "how long is a year on saturn": "29.4", "what is the diameter of the earth": "12,756", "what is the largest planet in our solar system": "Jupiter", "which planet is the hottest": "Venus", "which planet has the most moons": "Saturn",
       "what is the closest planet to the sun": "Mercury", "gravity on the moon": "1.6", "how long does it take for mars to orbit the sun": "687", "what is the speed of light?": "299,792,458 m·s⁻¹ (exact)", "what is the value of the planck constant": "6.62607015 × 10⁻³⁴", "what is avogadro's number": "6.02214076 × 10²³", "gravitational constant": "6.6743 × 10⁻¹¹", "what is the mass of an electron": "9.1093837139 × 10⁻³¹", "what is the gas constant": "8.31446",
       "what is the formula for kinetic energy": "Eₖ = ½mv²", "kinetic energy formula": "m: mass", "how many people speak ukrainian": "35 million (first language) people, as of 2019", "what language family does ukrainian belong to": "East Slavic", "what alphabet does ukrainian use": "Cyrillic", "who created python": "Guido", "when was python released": "1991", "who designed the go programming language": "Ken Thompson"}
NOT = ["who created go", "what is iron", "why does iron rust", "what is the formula of water", "how many moons", "what is the speed of light in water", "what is the density of population in china", "what is the symbol of love", "which element is essential for bones", "who discovered america", "when was gold rush discovered", "what is the mass of the sun", "what is a planet", "how big is the apple", "what is the group of seven", "what is the meaning of life",
       "how far is mars from earth", "how long is a day", "who made gone with the wind", "when was mercury poisoning discovered", "lead singer of queen", "what is the smallest country in the world", "what is the temperature of the core of the sun", "what is the largest moon of saturn", "how old is jupiter", "who invented the telephone", "what is the period of the french revolution", "symbol of peace", "what is the most spoken language", "is mercury a metal"]


def main():
    bad = 0
    for t, want in TEX.items():
        got = S.readable(S.tex_of(t)); ok = got == want; bad += not ok
        if not ok: print("TEX", t, "->", got, "| want", want)
    for t, want in ML.items():
        got = S.readable(S.tex_of(f'<math class="mwe" xmlns="http://www.w3.org/1998/Math/MathML"><mrow><mstyle displaystyle="true">{t}</mstyle></mrow></math>')); ok = got == want; bad += not ok
        if not ok: print("MATHML", t[:80], "->", got, "| want", want)
    d = tempfile.mkdtemp(); rec = dict(D.RECIPES["science-facts"])
    def run(get):
        D.RECIPES["science-facts"] = {**rec, "run": lambda b: S.collect_science(b, get, 0)}
        try: return D.collect(d, "science-facts")
        finally: D.RECIPES["science-facts"] = rec
    card = run(fake); print({t["name"]: t["rows"] for t in card["tables"]}, "|", card["notes"]); T = Tables(d)
    for q, want in ASK.items():
        r = T.answer(q); ok = r and want.lower() in r[0].lower(); bad += not ok; print("ok  " if ok else "BAD ", q, "=>", (r[0] if r else None))
    for q in NOT:
        r = T.answer(q); bad += bool(r)
        if r: print("BAD  should pass on:", q, "=>", r[0][:100])
    hold = [json.loads(l)["question"] for f in ("holdout", "train", "science") for l in open(Path(S.__file__).parent / "data" / "gym" / f"{f}.jsonl", encoding="utf-8")]; hits = [(q, r[0]) for q in hold for r in [T.answer(q)] if r]
    print(len(hits), "of", len(hold), "gym questions are answered from the table:"); [print("   ", q, "=>", a[:110].replace("\n", " / ")) for q, a in hits]
    for q, w in (("5 atm to pascal", "506625"), ("what is 20 psi in bar", "1.37895"), ("how many joules in a calorie", "4.184"), ("how many feet in a mile", "5280"), ("100 F in C", "37.7778")):
        a = str(answer_local(q)); bad += w not in a; print("unit", q, a)
    d2 = tempfile.mkdtemp(); d = d2
    def off(u, tries=1): raise RuntimeError("no internet")
    card = run(off); r = Tables(d2).answer("how many moons does saturn have"); print("offline:", card["notes"][:90], "|", r and r[0]); bad += not r
    print("ALL OK" if not bad else f"{bad} BAD"); return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
