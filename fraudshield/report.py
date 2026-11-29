"""Describe a generated dataset and check it's a fair ML problem.

    python -m fraudshield.report data            # writes docs/data_report.md + docs/img/*.png

The key check is "single-signal AUC": how well ONE simple clue (night time, new device,
new payee, big amount for this user...) separates fraud from normal on its own.
  * AUC 0.5 = useless clue, 1.0 = perfect.
  * If any single clue scored ~1.0, the dataset would be too easy and a model's score meaningless.
  * We want several clues that each help a bit (0.55-0.85), so the model must COMBINE them.
These clues are computed point-in-time (only from earlier transactions), like real features.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .simulator import load_transactions  # noqa: E402

DOCS = Path(__file__).resolve().parent.parent / "docs"


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """ROC-AUC via the rank-sum (Mann-Whitney U) formula: P(random fraud scores above random normal)."""
    ranks = pd.Series(score).rank(method="average").to_numpy()
    pos = label == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def simple_signals(tx: pd.DataFrame) -> pd.DataFrame:
    """A few hand-made clues, each using only the payer's PAST transactions (no peeking ahead)."""
    tx = tx.sort_values("ts", kind="stable").copy()
    g = tx.groupby("payer_id", sort=False)
    out = pd.DataFrame(index=tx.index)
    day = pd.Timedelta(days=1)
    payer_first = g["ts"].transform("min")
    device_first = tx.groupby(["payer_id", "device_id"])["ts"].transform("min")
    payee_first = tx.groupby(["payer_id", "payee_vpa"])["ts"].transform("min")
    out["night_0_to_5am"] = tx["ts"].dt.hour.lt(6).astype(int)
    # "new" = first seen within the last 24 h, so every payment in a burst from a new phone counts
    out["new_device_24h"] = ((tx["ts"] - device_first < day) & (device_first > payer_first)).astype(int)
    out["new_payee_24h"] = (tx["ts"] - payee_first < day).astype(int)
    home = g["city"].transform(lambda s: s.mode().iloc[0])
    out["away_from_home_city"] = tx["city"].ne(home).astype(int)
    past_median = g["amount"].transform(lambda s: s.shift().expanding().median()).fillna(tx["amount"].median())
    out["amount_vs_usual"] = tx["amount"] / past_median
    out["payments_last_10min"] = g["ts"].transform(_count_previous_within(600))
    return out.loc[tx.index]


def _count_previous_within(seconds: int):
    """For each payment, how many of the same payer's payments happened in the previous `seconds`."""
    def count(ts: pd.Series) -> pd.Series:
        t = ts.to_numpy().astype("datetime64[s]").astype("int64")
        return pd.Series(np.arange(len(t)) - np.searchsorted(t, t - seconds, side="left"), index=ts.index)
    return count


WARMUP_DAYS = 7


def build(folder: str) -> str:
    full = load_transactions(folder)
    sig = simple_signals(full)                         # computed on everything (history matters) ...
    keep = full["ts"] >= full["ts"].min().normalize() + pd.Timedelta(days=WARMUP_DAYS)
    tx, sig = full[keep], sig[keep]                    # ... but measured after a week of history
    y = tx["is_fraud"].to_numpy()
    fraud = tx[tx.is_fraud == 1]
    img = DOCS / "img"
    img.mkdir(parents=True, exist_ok=True)

    # ---- per-scenario profile
    prof = []
    for ft, grp in fraud.groupby("fraud_type"):
        s = sig.loc[grp.index]
        prof.append((ft, grp["incident_id"].nunique(), len(grp), int(grp["amount"].median()),
                     s["night_0_to_5am"].mean(), s["new_device_24h"].mean(), s["new_payee_24h"].mean(),
                     s["away_from_home_city"].mean()))
    normal = sig[tx.is_fraud == 0]
    prof.append(("*normal payments*", "–", int((tx.is_fraud == 0).sum()), int(tx.loc[tx.is_fraud == 0, "amount"].median()),
                 normal["night_0_to_5am"].mean(), normal["new_device_24h"].mean(), normal["new_payee_24h"].mean(),
                 normal["away_from_home_city"].mean()))

    # ---- single-signal AUCs
    aucs = {name: auc(sig[name].to_numpy(dtype=float), y) for name in sig.columns}
    aucs["raw amount (₹)"] = auc(tx["amount"].to_numpy(dtype=float), y)

    # ---- charts
    fig, ax = plt.subplots(figsize=(7, 3.2))
    hours = tx["ts"].dt.hour
    for lab, name, color in ((0, "normal", "#4C78A8"), (1, "fraud", "#E45756")):
        share = hours[tx.is_fraud == lab].value_counts(normalize=True).reindex(range(24), fill_value=0)
        ax.plot(range(24), share * 100, marker="o", ms=3, label=name, color=color)
    ax.set(xlabel="hour of day", ylabel="% of transactions", title="When payments happen", xticks=range(0, 24, 3))
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(img / "hour_of_day.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    bins = np.logspace(0, 5, 41)
    # % of each class per bin (not "density": with log-width bins, density would exaggerate the tiny amounts)
    for data, name, color in ((tx.loc[tx.is_fraud == 0, "amount"], "normal", "#4C78A8"),
                              (fraud["amount"], "fraud", "#E45756")):
        ax.hist(data, bins=bins, weights=np.full(len(data), 100 / len(data)), alpha=0.6, label=name, color=color)
    ax.set(xscale="log", xlabel="amount (₹, log scale)", ylabel="% of transactions", title="Payment amounts")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(img / "amounts.png", dpi=130)
    plt.close(fig)

    lines = [
        "# Dataset report",
        "",
        f"Generated from `{folder}` · {len(full):,} transactions · {full.payer_id.nunique():,} users · "
        f"{full.ts.min():%d %b %Y} – {full.ts.max():%d %b %Y}. Statistics below cover days {WARMUP_DAYS + 1}+ "
        f"({len(tx):,} transactions), so every user has a week of history.",
        "",
        f"**Fraud rate: {tx.is_fraud.mean():.2%}** ({int(tx.is_fraud.sum()):,} fraudulent transactions in "
        f"{fraud.incident_id.nunique():,} incidents). Like real payments data, it's heavily imbalanced: a model that "
        "always says \"not fraud\" is 99.5% *accurate* and completely useless. That's why accuracy is never used here.",
        "",
        "## Fraud scenarios",
        "",
        "| Scenario | Incidents | Transactions | Median ₹ | At night (0–5 am) | New device (24 h) | New payee (24 h) | Away from home city |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines += [f"| {n} | {i} | {c:,} | {m:,} | {a:.0%} | {b:.0%} | {p:.0%} | {d:.0%} |" for n, i, c, m, a, b, p, d in prof]
    lines += [
        "",
        "Each scenario leaves a different trace, and **social engineering** (victim pays from their own phone, "
        "in their own city, in the daytime) leaves almost none of the obvious ones. It can only be caught through "
        "who receives the money and how unusual the amount is.",
        "",
        "## Is it a fair ML problem? Single-signal AUC",
        "",
        "How well does each clue *alone* separate fraud from normal? (0.5 = no better than a coin flip, 1.0 = perfect)",
        "",
        "| Clue (computed from past data only) | AUC alone |",
        "|---|---|",
    ]
    lines += [f"| {k.replace('_', ' ')} | {v:.3f} |" for k, v in sorted(aucs.items(), key=lambda kv: -kv[1])]
    best = max(aucs.values())
    lines += [
        "",
        (f"The best single clue reaches {best:.2f}: useful, but far from perfect. Normal users also get new phones, "
         "travel, pay new people and make big purchases, so a good model has to **combine** clues. That's the job of Phase 2.")
        if best < 0.95 else "⚠️ One clue alone almost separates the classes: the simulator is too easy.",
        "",
        "## Charts",
        "",
        "![Share of normal and fraudulent payments by hour of day](img/hour_of_day.png)",
        "",
        "![Distribution of payment amounts for normal and fraudulent payments](img/amounts.png)",
        "",
        "Ground truth (`truth.json`: mule accounts, fake merchants, incidents) is for evaluation only and is never "
        "used as a model feature.",
    ]
    text = "\n".join(lines) + "\n"
    (DOCS / "data_report.md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(build(sys.argv[1] if len(sys.argv) > 1 else "data"))
