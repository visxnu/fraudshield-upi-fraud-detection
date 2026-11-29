"""Metrics that make sense for rare-event detection, and business-cost thresholds.

At 0.5% fraud, "accuracy" rewards a model that never flags anything (99.5%!). Instead:
  PR-AUC (average precision)   how well the ranking puts fraud at the top; baseline = fraud rate
  recall @ FPR 0.1% / 0.5%     share of fraud caught if we may only bother 1 in 1,000 (or 5 in 1,000)
                               innocent payments: the real-world operating constraint
  money caught                 share of fraudulent RUPEES stopped (big frauds matter more)

Thresholds are chosen on the VALIDATION period, then reported on the untouched TEST period.
"""
from dataclasses import dataclass

import numpy as np

REVIEW_COST = 75        # ₹: analyst time + customer friction for one alert (a false alarm costs this)
BLOCK_PRECISION = 0.90  # auto-block only where at least 90% of blocked payments are really fraud


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    """PR-AUC as average precision: mean precision at the rank of each true fraud."""
    order = np.argsort(-score, kind="stable")
    y = y[order]
    hits = np.cumsum(y)
    precision_at_hit = hits[y == 1] / (np.flatnonzero(y == 1) + 1)
    return float(precision_at_hit.mean()) if len(precision_at_hit) else 0.0


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    ranks = np.empty(len(score))
    order = np.argsort(score, kind="stable")
    sorted_scores = score[order]
    # average ranks for ties
    _, first, counts = np.unique(sorted_scores, return_index=True, return_counts=True)
    avg = first + (counts + 1) / 2
    ranks[order] = np.repeat(avg, counts)
    pos = y == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def recall_at_fpr(y: np.ndarray, score: np.ndarray, fpr: float) -> float:
    """Recall when the threshold lets through at most `fpr` of legitimate payments as alerts."""
    neg = np.sort(score[y == 0])[::-1]
    k = int(np.floor(fpr * len(neg)))
    threshold = neg[k] if k < len(neg) else -np.inf
    return float((score[y == 1] > threshold).mean())


@dataclass
class Thresholds:
    review: float      # score >= review -> send to an analyst (or step-up auth such as re-entering UPI PIN)
    block: float       # score >= block  -> decline immediately


def choose_thresholds(y: np.ndarray, score: np.ndarray, amount: np.ndarray) -> Thresholds:
    """review: minimise (missed fraud ₹) + REVIEW_COST × (alerts). block: lowest score with ≥90% precision."""
    order = np.argsort(-score, kind="stable")
    s, yy, amt = score[order], y[order], amount[order]
    alerts = np.arange(1, len(s) + 1)
    caught_money = np.cumsum(amt * yy)
    total_cost = (amt[yy == 1].sum() - caught_money) + REVIEW_COST * alerts
    i = int(np.argmin(total_cost))
    review = float(s[i])
    precision = np.cumsum(yy) / alerts
    ok = np.flatnonzero((precision >= BLOCK_PRECISION) & (alerts >= 20))
    block = float(s[ok.max()]) if len(ok) else 1.0
    return Thresholds(review=review, block=max(block, review))


def evaluate(y: np.ndarray, score: np.ndarray, amount: np.ndarray, th: Thresholds, days: float) -> dict:
    flagged = score >= th.review
    blocked = score >= th.block
    fraud = y == 1
    return {
        "pr_auc": average_precision(y, score),
        "roc_auc": roc_auc(y, score),
        "recall_at_fpr_0.1%": recall_at_fpr(y, score, 0.001),
        "recall_at_fpr_0.5%": recall_at_fpr(y, score, 0.005),
        "recall": float(flagged[fraud].mean()),
        "precision": float(fraud[flagged].mean()) if flagged.any() else 0.0,
        "money_caught": float(amount[flagged & fraud].sum() / amount[fraud].sum()),
        "alerts_per_day": float(flagged.sum() / days),
        "false_alarms_per_day": float((flagged & ~fraud).sum() / days),
        "blocked_recall": float(blocked[fraud].mean()),
        "blocked_precision": float(fraud[blocked].mean()) if blocked.any() else 0.0,
    }
