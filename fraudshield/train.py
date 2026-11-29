"""Train and compare fraud models on a TIME-BASED split.

    python -m fraudshield.train --data data            # features (cached), 4 models, report, MLflow

        days 1-7    warm-up only (builds each user's history; no labels used)
        days 8-41   TRAIN
        days 42-50  VALIDATION  (early stopping + choosing thresholds)
        days 51-60  TEST        (touched once, for the final numbers)

A random split would let the model learn from the "future" (e.g. a mule account seen
in December helping score a payment in November): optimistic numbers that collapse
in production. Splitting by time mimics deployment: train on the past, score the future.
"""
import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from . import registry  # noqa: E402
from .features import DESCRIPTIONS, FEATURE_VERSION, FEATURES, build_feature_table  # noqa: E402
from .metrics import Thresholds, choose_thresholds, evaluate  # noqa: E402
from .simulator import load_transactions  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DOCS, MODELS = ROOT / "docs", ROOT / "models"
SPLITS = {"train": (7, 41), "valid": (41, 50), "test": (50, 60)}       # [start_day, end_day)
XGB_PARAMS = {"objective": "binary:logistic", "eval_metric": "aucpr", "eta": 0.05, "max_depth": 6,
              "min_child_weight": 2, "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist",
              "scale_pos_weight": 5, "seed": 0}


# ------------------------------------------------------------------ data
def load_dataset(folder: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Transactions + features. Features are cached because replaying history takes ~90 s."""
    folder = Path(folder)
    tx = load_transactions(folder)
    cache = folder / "features.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        fresh = ("version" in z and int(z["version"]) == FEATURE_VERSION and list(z["columns"]) == FEATURES
                 and len(z["X"]) == len(tx))
        if fresh:
            return tx, pd.DataFrame(z["X"], columns=FEATURES, index=tx.index)
    merchants = pd.read_csv(folder / "merchants.csv.gz")
    X = build_feature_table(tx, merchants)
    np.savez_compressed(cache, X=X.to_numpy(), columns=np.array(FEATURES), version=np.array(FEATURE_VERSION))
    return tx, X


def split_masks(tx: pd.DataFrame, splits: dict = SPLITS) -> dict[str, np.ndarray]:
    day = ((tx["ts"] - tx["ts"].min().normalize()).dt.days).to_numpy()
    return {name: (day >= a) & (day < b) for name, (a, b) in splits.items()}


# ------------------------------------------------------------------ models
def rules_score(X: pd.DataFrame) -> np.ndarray:
    """What a bank might run BEFORE machine learning: a few hand-written rules, each adding points."""
    new_device = (X["device_new"] == 1) | (X["device_age_hours"] < 24)
    score = (0.35 * (new_device & (X["amount_vs_median"] > 3))
             + 0.25 * ((X["payee_new_for_payer"] == 1) & (X["amount_vs_median"] > 10))
             + 0.15 * ((X["is_night"] == 1) & (X["log_amount"] > np.log1p(10000)))
             + 0.15 * (X["txns_10m"] >= 3)
             + 0.10 * (X["small_txns_1h"] >= 2))
    return score.to_numpy(dtype=float)


def fit_xgb(Xtr, ytr, Xva, yva, weight=None) -> xgb.Booster:
    """XGBoost with early stopping on validation PR-AUC (also used by the monitor to train challengers).
    `weight` lets retraining count recent examples more (new fraud tactics are rare at first)."""
    dtr, dva = xgb.DMatrix(Xtr, label=ytr, weight=weight), xgb.DMatrix(Xva, label=yva)
    return xgb.train(XGB_PARAMS, dtr, num_boost_round=2000, evals=[(dva, "valid")],
                     early_stopping_rounds=100, verbose_eval=False)


def fit_models(Xtr, ytr, Xva, yva) -> dict:
    models = {}
    t0 = time.time()
    models["Logistic regression"] = make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)).fit(Xtr, ytr)
    models["Random forest"] = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, max_features="sqrt", class_weight="balanced_subsample",
        n_jobs=-1, random_state=0).fit(Xtr, ytr)
    booster = fit_xgb(Xtr, ytr, Xva, yva)
    models["XGBoost"] = booster
    print(f"trained 3 ML models in {time.time() - t0:.0f}s (XGBoost stopped at {booster.best_iteration + 1} trees)")
    return models


def predict(model, X: pd.DataFrame) -> np.ndarray:
    if model == "rules":
        return rules_score(X)
    if isinstance(model, xgb.Booster):
        return model.predict(xgb.DMatrix(X), iteration_range=(0, model.best_iteration + 1))
    return model.predict_proba(X)[:, 1]


# ------------------------------------------------------------------ reporting
def pr_curve(y, score):
    order = np.argsort(-score, kind="stable")
    yy = y[order]
    tp = np.cumsum(yy)
    k = np.arange(1, len(yy) + 1)
    return tp / max(1, yy.sum()), tp / k                   # recall, precision


def charts(y, scores: dict, booster: xgb.Booster, scenario_recall: dict) -> None:
    img = DOCS / "img"
    img.mkdir(parents=True, exist_ok=True)
    colors = {"Rules (no ML)": "#9D9D9D", "Logistic regression": "#72B7B2", "Random forest": "#F58518",
              "XGBoost": "#4C78A8"}

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, s in scores.items():
        r, p = pr_curve(y, s)
        ax.plot(r, p, label=name, color=colors[name], lw=2 if name == "XGBoost" else 1.4)
    ax.axhline(y.mean(), color="#bbb", ls=":", lw=1)
    ax.text(0.01, y.mean() + 0.015, f"random guessing ({y.mean():.1%})", color="#888", fontsize=8)
    ax.set(xlabel="recall (share of fraud caught)", ylabel="precision (share of alerts that are fraud)",
           title="Precision-recall on the test period (days 51-60)", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(frameon=False, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(img / "pr_curves.png", dpi=130)
    plt.close(fig)

    gain = booster.get_score(importance_type="total_gain")
    top = sorted(gain.items(), key=lambda kv: kv[1])[-12:]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.barh([DESCRIPTIONS.get(k, k) for k, _ in top], [v / sum(gain.values()) * 100 for _, v in top], color="#4C78A8")
    ax.set(xlabel="% of total gain", title="What XGBoost relies on (top 12)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(img / "feature_importance.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3))
    names = list(scenario_recall)
    ax.barh(names, [scenario_recall[n] * 100 for n in names], color="#4C78A8")
    for i, n in enumerate(names):
        ax.text(scenario_recall[n] * 100 + 1, i, f"{scenario_recall[n]:.0%}", va="center", fontsize=9)
    ax.set(xlim=(0, 110), xlabel="% of fraudulent payments flagged", title="Caught by scenario (XGBoost, test period)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(img / "recall_by_scenario.png", dpi=130)
    plt.close(fig)


def log_mlflow(results: dict, thresholds: dict, booster: xgb.Booster, model_path: Path) -> str | None:
    """Experiment tracking: every run's parameters, metrics and artifacts, comparable in the MLflow UI."""
    try:
        import mlflow
    except ImportError:
        return None
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"))
    mlflow.set_experiment("fraudshield")
    with mlflow.start_run(run_name=f"compare-{datetime.now():%Y%m%d-%H%M}") as run:
        mlflow.log_params({f"xgb_{k}": v for k, v in XGB_PARAMS.items()} | {"splits": json.dumps(SPLITS),
                                                                             "n_features": len(FEATURES)})
        for name, m in results.items():
            key = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
            mlflow.log_metrics({f"{key}.{k.replace('%', 'pct')}": v for k, v in m.items()})
        mlflow.log_params({"threshold_review": thresholds["XGBoost"].review,
                           "threshold_block": thresholds["XGBoost"].block,
                           "xgb_trees": booster.best_iteration + 1})
        for f in ("pr_curves.png", "feature_importance.png", "recall_by_scenario.png"):
            mlflow.log_artifact(str(DOCS / "img" / f))
        mlflow.log_artifact(str(model_path))
        return run.info.run_id


def write_report(results: dict, op: dict, scenario_recall: dict, meta: dict) -> None:
    order = ["Rules (no ML)", "Logistic regression", "Random forest", "XGBoost"]
    lines = [
        "# Model report",
        "",
        f"Trained {meta['trained_at']} · {meta['n_train']:,} training payments (days 8-41) · "
        f"tested on {meta['n_test']:,} unseen payments from days 51-60 ({meta['test_fraud']} fraudulent).",
        "",
        "## Comparison on the test period",
        "",
        "| Model | PR-AUC | ROC-AUC | Recall @ 0.1% false alarms | Recall @ 0.5% false alarms |",
        "|---|---|---|---|---|",
    ]
    lines += [f"| {n} | {results[n]['pr_auc']:.3f} | {results[n]['roc_auc']:.3f} | "
              f"{results[n]['recall_at_fpr_0.1%']:.1%} | {results[n]['recall_at_fpr_0.5%']:.1%} |" for n in order]
    lines += [
        "",
        f"Random guessing would score a PR-AUC of {meta['fraud_rate']:.3f} (the fraud rate).",
        "",
        "![Precision-recall curves](img/pr_curves.png)",
        "",
        "## XGBoost at its operating point",
        "",
        f"Thresholds were chosen on the validation period: **review** at score ≥ {op['review']:.3f} "
        f"(minimises missed-fraud ₹ + ₹75 per alert) and **block** at score ≥ {op['block']:.3f} (≥90% precision).",
        "",
        "| On the test period (10 days) | Value |",
        "|---|---|",
        f"| Fraudulent payments flagged (review or block) | {results['XGBoost']['recall']:.1%} |",
        f"| **Fraudulent rupees stopped** | **{results['XGBoost']['money_caught']:.1%}** |",
        f"| Alerts that are real fraud (precision) | {results['XGBoost']['precision']:.1%} |",
        f"| Alerts per day / false alarms per day | {results['XGBoost']['alerts_per_day']:.0f} / "
        f"{results['XGBoost']['false_alarms_per_day']:.0f} (out of ~{meta['test_per_day']:,} payments a day) |",
        f"| Blocked automatically: share of fraud / precision | {results['XGBoost']['blocked_recall']:.1%} / "
        f"{results['XGBoost']['blocked_precision']:.1%} |",
        "",
        "![Recall by fraud scenario](img/recall_by_scenario.png)",
        "",
        "![Feature importance](img/feature_importance.png)",
    ]
    (DOCS / "model_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ main
def run(folder: str = "data", use_mlflow: bool = True) -> dict:
    tx, X = load_dataset(folder)
    masks = split_masks(tx)
    y, amount = tx["is_fraud"].to_numpy(), tx["amount"].to_numpy(dtype=float)
    tr, va, te = masks["train"], masks["valid"], masks["test"]
    print(f"train {tr.sum():,} ({y[tr].sum()} fraud) · valid {va.sum():,} ({y[va].sum()}) · "
          f"test {te.sum():,} ({y[te].sum()})")

    models = {"Rules (no ML)": "rules", **fit_models(X[tr], y[tr], X[va], y[va])}
    test_days = SPLITS["test"][1] - SPLITS["test"][0]
    results, thresholds, test_scores = {}, {}, {}
    for name, model in models.items():
        s_va, s_te = predict(model, X[va]), predict(model, X[te])
        thresholds[name] = choose_thresholds(y[va], s_va, amount[va])
        results[name] = evaluate(y[te], s_te, amount[te], thresholds[name], test_days)
        test_scores[name] = s_te
        print(f"{name:<20} PR-AUC {results[name]['pr_auc']:.3f}  recall@0.1%FPR "
              f"{results[name]['recall_at_fpr_0.1%']:.1%}  money caught {results[name]['money_caught']:.1%}")

    booster, th = models["XGBoost"], thresholds["XGBoost"]
    flagged = test_scores["XGBoost"] >= th.review
    test_tx = tx[te]
    scenario_recall = {ft: float(flagged[(test_tx["fraud_type"] == ft).to_numpy()].mean())
                       for ft in sorted(test_tx.loc[test_tx.is_fraud == 1, "fraud_type"].unique())}

    version = datetime.now().strftime("v%Y%m%d-%H%M%S")
    card = {"version": version, "features": FEATURES,
            "best_iteration": booster.best_iteration, "thresholds": {"review": th.review, "block": th.block},
            "test_metrics": results["XGBoost"], "scenario_recall": scenario_recall, "splits": SPLITS,
            "params": XGB_PARAMS, "trained_at": datetime.now().isoformat(timespec="seconds")}
    registry.register(MODELS, booster, card, reason="offline training run (train.py)")
    registry.promote(MODELS, version, reason=f"offline training: test PR-AUC {results['XGBoost']['pr_auc']:.3f}")
    model_path = MODELS / f"fraud_xgb_{version}.json"

    charts(y[te], test_scores, booster, scenario_recall)
    meta = {"trained_at": card["trained_at"][:16].replace("T", " "), "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "test_fraud": int(y[te].sum()), "fraud_rate": float(y[te].mean()),
            "test_per_day": int(te.sum() / test_days)}
    write_report(results, {"review": th.review, "block": th.block}, scenario_recall, meta)
    run_id = log_mlflow(results, thresholds, booster, model_path) if use_mlflow else None
    print(f"saved {model_path.name} (champion) · report docs/model_report.md"
          + (f" · MLflow run {run_id[:8]}" if run_id else ""))
    return {"results": results, "thresholds": thresholds, "scenario_recall": scenario_recall, "card": card}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--no-mlflow", action="store_true")
    a = ap.parse_args()
    run(a.data, use_mlflow=not a.no_mlflow)


if __name__ == "__main__":
    main()
