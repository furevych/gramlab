"""Choosing the answer among the ten passages that were read: not the highest score alone, but everything that speaks for it (docs/PICKER.md).

Agreement comes first: the same words marked in other passages, and in other ARTICLES, speak for an answer; words of the question repeated as the answer speak against it.
The weights were learned on the 1,000 practice questions (they are in no exam and in no training file) and checked by leaving every fifth part out:
27.6% right instead of 25.6% from the same passages; with 100 confident mistakes 75 confident right answers instead of 65. The exam decides whether it stays."""
import re
import numpy as np

NAMES = ("reader", "picker", "agree", "agree other article", "mentioned", "kind fits", "question words missing", "echo", "length", "library", "whole article", "place", "title misses")
WEIGHT = (.5008, .9874, .2340, .2256, -.2424, .0136, .1240, -.2190, .0419, .1537, .2566, -.3083, -.2245)
MEAN = (-1.2653, 4.4931, .3864, .1638, .8039, .7551, .3253, .0519, 2.0838, .4334, .0998, 4.5, .6248)
STEP = (3.7185, 3.0699, .7206, .4997, 1.076, .3196, .2145, .175, 1.651, .4955, .2997, 2.8723, .2587)
SURE = 2.85          # as many confident mistakes as before (12.4% of the practice questions), about a fifth more confident right answers
MONTHS = "january february march april may june july august september october november december".split()


def norm(s): return " " + re.sub(r"\s+", " ", re.sub(r"\b(?:a|an|the)\b", " ", re.sub(r"[^\w\s]", " ", str(s).lower().replace(",", "")))).strip() + " "


def kind_fits(q, a):
    """does the answer look like what was asked for: a date, a number, a name"""
    low = q.lower(); w = next((x for x in low.split() if x in ("who", "whose", "when", "where", "which", "what", "how")), "")
    if w == "when": return float(bool(re.search(r"\d", a)) or any(x in a.lower() for x in MONTHS))
    if "how many" in low or "how much" in low: return float(bool(re.search(r"\d|one|two|three|four|five|six|seven|eight|nine|ten", a.lower())))
    if w in ("who", "whose", "where"): return float(bool(re.search(r"[A-Z]", a)) and not re.fullmatch(r"[\d\W]+", a))
    return .5


def signs(q, passages, read, picker, weight, library=None, article=None):
    """one row of NAMES for every passage; passages [(title, text)] in the picker's order, read [(score, first, last)]"""
    from .dialogue import content, missing_words
    n = len(passages); library, article = library or [0] * n, article or [0] * n; c = max(1, len(content(q))); qw = set(norm(q).split()); said = [f"{t}. {x}"[r[1]:r[2]] for (t, x), r in zip(passages, read)]; A = [norm(a).strip() for a in said]
    t = np.array([r[0] + weight * p for r, p in zip(read, picker)]); pr = np.exp((t - t.max()) / 4); T = [norm(x) for _, x in passages]; out = []
    for i, (title, text) in enumerate(passages):
        a = A[i]; long = len(a) > 3
        same = [m for m in range(n) if m != i and a and A[m] and (a == A[m] or long and (f" {a} " in f" {A[m]} " or f" {A[m]} " in f" {a} "))]; men = {passages[m][0] for m in range(n) if m != i and long and f" {a} " in T[m]}
        out.append([read[i][0], picker[i], sum(pr[m] for m in same), sum(pr[m] for m in same if passages[m][0] != title), len(men), kind_fits(q, said[i]), len(missing_words(q, f"{title} {text}")) / c,
                    float(np.mean([w in qw for w in a.split()])) if a else 1., min(12, len(a.split())), float(bool(library[i])), float(bool(article[i])), i, len(missing_words(q, title)) / c])
    return np.array(out, float)


def scores(*a, **k): return (signs(*a, **k) - np.array(MEAN)) / np.array(STEP) @ np.array(WEIGHT)
