"""What most quick analyses do: a correlation and p < 0.05. Kept here to show why that is not enough."""
import numpy as np
from scipy import stats

CARD = {"name": "plain_correlation", "does": "Rank correlation with the outcome, p < 0.05.", "made_by": "gramlab", "limits": "Believes every trap in truth.py."}


def run(t):
    y, out = t.values[t.outcome], []
    for k in t.factors:
        x = t.values[k]; ok = ~np.isnan(x) & ~np.isnan(y); r, p = stats.spearmanr(x[ok], y[ok]); out.append({"factor": k, "verdict": "real" if p < .05 else "not real", "way": "higher" if r > 0 else "lower", "why": f"rank correlation {r:.2f}, p = {p:.3g}"})
    return out
