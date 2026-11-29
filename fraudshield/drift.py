"""Data drift: does this week's traffic look like the data the model was trained on?

Population Stability Index (PSI), the standard in credit and fraud risk:
    split the REFERENCE (training) values into ~10 bins by quantile, then
    PSI = Σ (actual% - expected%) × ln(actual% / expected%)
Rule of thumb:  < 0.1 stable · 0.1-0.25 moderate shift · > 0.25 major shift.

Drift metrics need NO labels, so they're available immediately, while fraud labels arrive
days later (victims report fraud late). They're an early warning: a shift doesn't prove the
model got worse, which is why the monitor also tracks delayed-label performance.
"""
import numpy as np
import pandas as pd

STABLE, MAJOR = 0.10, 0.25
EPS = 1e-4


def psi(reference: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    reference, actual = np.asarray(reference, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) <= 2:                       # (near-)constant or binary feature: compare value frequencies
        values = np.unique(np.concatenate([reference, actual]))
        exp = np.array([(reference == v).mean() for v in values])
        act = np.array([(actual == v).mean() for v in values])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        exp = np.histogram(reference, edges)[0] / len(reference)
        act = np.histogram(actual, edges)[0] / len(actual)
    exp, act = np.clip(exp, EPS, None), np.clip(act, EPS, None)
    return float(np.sum((act - exp) * np.log(act / exp)))


def level(value: float) -> str:
    return "major" if value > MAJOR else "moderate" if value > STABLE else "stable"


# Features that grow with the calendar (how long we've known a user or payee). They "drift" every week
# by construction, so PSI on them is noise, not a signal. Lesson from the first monitoring run.
TIME_TRENDING = {"payer_history_log", "payee_age_days", "payee_times_paid_log", "payer_age_days"}


def feature_drift(reference: pd.DataFrame, actual: pd.DataFrame, top: int = 5) -> list[tuple[str, float]]:
    """PSI per feature, largest first (time-trending features excluded)."""
    scores = [(c, psi(reference[c].to_numpy(), actual[c].to_numpy()))
              for c in reference.columns if c not in TIME_TRENDING]
    return sorted(scores, key=lambda kv: -kv[1])[:top]


def score_psi(reference_scores: np.ndarray, actual_scores: np.ndarray) -> float:
    """PSI of model scores on the log-odds scale, where fraud scores aren't all squashed near 0."""
    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    return psi(logit(reference_scores), logit(actual_scores))
