"""What every lab module receives and returns. numpy only.

A module is ONE file, lab/modules/<name>.py, with
    CARD = {"name": ..., "does": one sentence, "made_by": ..., "limits": one sentence}
    def run(t): ...            # t is a Table; returns a list of findings, one per factor it has an opinion about

A finding is a dict:
    factor   column name, or a list of two names for a pair that only matters together
    verdict  one of VERDICTS
    way      "higher" or "lower": what more of the factor does to the outcome (verdicts real and opposite)
    why      one plain sentence with the numbers that decided it
    optional: effect, range [low, high], unit, group {column: value}, because [names of the factors that explain it], score 0-10
"""
import numpy as np

VERDICTS = {
    "real": "stays after a fair comparison and is seen again in other people",
    "curve": "too little and too much both matter",
    "opposite": "looks one way at first, but is the other way among comparable people (give the true way)",
    "through": "real pattern, but it goes through, or belongs to, a later factor",
    "not real": "nothing there, or fully explained by other factors",
    "cannot tell": "this table cannot answer it (for example: the factor is a result of the outcome)",
    "unsure": "a hint, not confirmed; costs nothing and earns nothing",
}
PLACES = ["given at birth", "background", "habits", "body", "conditions", "treatment", "measured today"]


class Table:
    """values: {column: numpy array, nan = missing}. info: {column: {"place": 0-6 or None, "because_of": outcome name or "", "told_by": ...}}
    outcome: name of the outcome column. round: 0/1 per person, two independent groups of people. stratum/cluster/weight: survey design."""
    def __init__(self, values, outcome, info=None, round=None, weight=None, stratum=None, cluster=None, notes=""):
        self.values = {k: np.asarray(v, float) for k, v in values.items()}; self.outcome = outcome; self.n = len(self.values[outcome])
        self.info = {k: {"place": None, "because_of": "", "told_by": "", **((info or {}).get(k) or {})} for k in self.values}
        self.round = np.zeros(self.n, int) if round is None else np.asarray(round); self.weight = np.ones(self.n) if weight is None else np.asarray(weight, float)
        self.stratum = np.zeros(self.n, int) if stratum is None else np.asarray(stratum); self.cluster = np.arange(self.n) if cluster is None else np.asarray(cluster); self.has_design = cluster is not None; self.notes = notes

    @property
    def factors(self): return [k for k in self.values if k != self.outcome]


def check_findings(t, F):
    """Raises ValueError with a readable reason when a module's answer does not follow the contract."""
    if not isinstance(F, list):
        raise ValueError("run(t) must return a list")
    for f in F:
        names = f.get("factor"); names = names if isinstance(names, (list, tuple)) else [names]
        if not names or any(n not in t.values or n == t.outcome for n in names):
            raise ValueError(f"unknown factor {f.get('factor')!r}")
        if f.get("verdict") not in VERDICTS:
            raise ValueError(f"{names}: verdict must be one of {', '.join(VERDICTS)}")
        if f["verdict"] in ("real", "opposite") and len(names) == 1 and f.get("way") not in ("higher", "lower"):
            raise ValueError(f"{names}: say the way, higher or lower")
        if not str(f.get("why", "")).strip():
            raise ValueError(f"{names}: say why")
    return F
