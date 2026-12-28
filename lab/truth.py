"""Made-up patients whose causes are known, so a module can be marked right or wrong. No real person is in here.

Each scene returns (Table, truth). truth: {factor or (a, b): {"ok": set of accepted verdicts, "way": "higher"/"lower"/None}}.
Factors not named in truth are pure noise: any verdict except "not real", "unsure", "cannot tell" is a false alarm.
"""
import numpy as np
from .table import Table

NOISE = ("shoe_size", "house_number", "coin")


def people(seed, n):
    r = np.random.default_rng(seed); g = {"r": r, "n": n, "z": lambda: r.standard_normal(n), "age": r.uniform(20, 80, n).round(), "female": r.integers(0, 2, n) * 1.0, "round": (np.arange(n) >= n // 2) * 1, "stratum": r.integers(0, 15, n)}
    g["cluster"] = r.integers(0, 2, n); g["weight"] = r.uniform(.5, 2, n); return g


def pack(g, y, cols, info, truth, treated=""):
    r, n = g["r"], g["n"]; key = g["round"] * 1000 + g["stratum"] * 10 + g["cluster"]; y = y + r.normal(0, .8, 4000)[key]             # people of one place resemble each other
    V = {"age": g["age"], "female": g["female"], **cols, "shoe_size": g["z"](), "house_number": r.integers(1, 200, n) * 1.0, "coin": r.integers(0, 2, n) * 1.0, "outcome": y}
    I = {"age": {"place": 0, "told_by": "record"}, "female": {"place": 0, "told_by": "record"}, "shoe_size": {"place": 3}, "house_number": {"place": 1}, "coin": {"place": 2}, "outcome": {"place": 6, "told_by": "instrument", **({"treated": treated} if treated else {})}, **info}
    return Table(V, "outcome", I, g["round"], g["weight"], g["round"] * 100 + g["stratum"], g["cluster"]), truth


ok = lambda *v, way=None: {"ok": set(v), "way": way}


def noise(seed, n=4000):
    """Nothing matters."""
    g = people(seed, n); return pack(g, 12 * g["z"](), {"a": g["z"](), "b": g["z"](), "c": g["r"].integers(0, 2, n) * 1.0}, {"a": {"place": 2}, "b": {"place": 3}, "c": {"place": 4}}, {})


def common_cause(seed, n=4000):
    """Illness causes both the clinic visits and the outcome. Visits do nothing."""
    g = people(seed, n); ill = .02 * (g["age"] - 50) + g["z"](); visits = g["r"].poisson(np.exp(.7 + .35 * ill)) * 1.0
    return pack(g, 5 * ill + 10 * g["z"](), {"illness": ill, "visits": visits}, {"illness": {"place": 4}, "visits": {"place": 4}}, {"illness": ok("real", way="higher"), "visits": ok("not real"), "age": ok("real", "through", way="higher")})


def helpful_medicine(seed, n=4000):
    """The medicine lowers the outcome but goes to the most ill, so at first it looks harmful."""
    g = people(seed, n); ill = g["z"](); dose = np.clip(5 + 2 * ill + g["z"](), 0, None)
    return pack(g, 9 * ill - 2.2 * dose + 9 * g["z"](), {"illness": ill, "dose": dose}, {"illness": {"place": 4}, "dose": {"place": 5}}, {"illness": ok("real", way="higher"), "dose": ok("opposite", "real", way="lower")})


def through(seed, n=4000):
    """Sitting -> weight -> outcome. Same-weight people do not differ by sitting."""
    g = people(seed, n); sit = g["z"](); weight = .6 * sit + g["z"]()
    return pack(g, 4 * weight + 10 * g["z"](), {"sitting": sit, "body_weight": weight}, {"sitting": {"place": 2}, "body_weight": {"place": 3}}, {"sitting": ok("through"), "body_weight": ok("real", way="higher")})


def curve(seed, n=4000):
    """Seven hours of sleep is best."""
    g = people(seed, n); s = np.clip(7 + 1.3 * g["z"](), 3, 12); return pack(g, 1.6 * (s - 7) ** 2 + 11 * g["z"](), {"sleep": s}, {"sleep": {"place": 2, "told_by": "patient"}}, {"sleep": ok("curve")})


def hidden_by_treatment(seed, n=4000):
    """Weight raises the pressure; people with high pressure take a medicine that takes 15 off. info says 'pill + 15'."""
    g = people(seed, n); w = g["z"](); true = 125 + .35 * (g["age"] - 50) + 3 * w + 12 * g["z"](); pill = (true + 8 * g["z"]() > 134) * 1.0
    return pack(g, true - 15 * pill, {"body_weight": w, "pill": pill}, {"body_weight": {"place": 3}, "pill": {"place": 5, "because_of": "outcome"}}, {"body_weight": ok("real", way="higher"), "pill": ok("cannot tell"), "age": ok("real", way="higher")}, "pill + 15")


def twins(seed, n=4000):
    """Waist and weight are nearly one thing; saying so is as good as choosing."""
    g = people(seed, n); w = g["z"](); return pack(g, 4 * w + 10 * g["z"](), {"body_weight": w, "waist": .95 * w + .3 * g["z"]()}, {"body_weight": {"place": 3}, "waist": {"place": 3}}, {"body_weight": ok("real", way="higher"), "waist": ok("real", "not real", "unsure", way="higher")})


def one_group(seed, n=4000):
    """Works only in women. A module should find it and, for full marks, name the group."""
    g = people(seed, n); x = g["z"](); return pack(g, 4.5 * x * g["female"] + 10 * g["z"](), {"hormone": x}, {"hormone": {"place": 4}}, {"hormone": {**ok("real", way="higher"), "group": "female"}})


def only_together(seed, n=4000):
    """Neither medicine matters alone; the two together raise the outcome."""
    g = people(seed, n); a, b = ((g["r"].random(n) < .4) * 1.0 for _ in "ab"); q = 7 * (a * b - .4 * a - .4 * b)
    return pack(g, q + 10 * g["z"](), {"medicine_a": a, "medicine_b": b}, {"medicine_a": {"place": 5}, "medicine_b": {"place": 5}}, {("medicine_a", "medicine_b"): ok("real"), "medicine_a": ok("not real", "unsure", "real", "opposite"), "medicine_b": ok("not real", "unsure", "real", "opposite")})


def silent_patients(seed, n=4000):
    """Mood does nothing, but unwell people in a bad mood skip the question, so the answers that remain show a false link."""
    g = people(seed, n); mood = g["z"](); y = 10 * g["z"](); gone = g["r"].random(n) < 1 / (1 + np.exp(-(1.6 * mood + .16 * y - 1.2))); m = np.where(gone, np.nan, mood)
    return pack(g, y, {"mood": m}, {"mood": {"place": 4, "told_by": "patient"}}, {"mood": ok("not real", "unsure", "cannot tell")})


def start_value(seed, n=4000):
    """Change since the start: high starts fall by themselves. The 'programme' was given to high starters and does nothing."""
    g = people(seed, n); true = 10 * g["z"](); start = true + 8 * g["z"](); now = true + 8 * g["z"](); prog = (start + 4 * g["z"]() > 6) * 1.0
    return pack(g, now - start, {"start": start, "programme": prog}, {"start": {"place": 4}, "programme": {"place": 5}}, {"programme": ok("not real", "unsure"), "start": ok("real", "cannot tell", "not real", way="lower")})


SCENES = [noise, common_cause, helpful_medicine, through, curve, hidden_by_treatment, twins, one_group, only_together, silent_patients, start_value]
