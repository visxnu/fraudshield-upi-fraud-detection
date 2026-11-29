import json

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from fraudshield import train as train_mod
from fraudshield.config import SimConfig
from fraudshield.metrics import Thresholds, average_precision, choose_thresholds, evaluate, recall_at_fpr, roc_auc
from fraudshield.simulator import Simulator, save

rng = np.random.default_rng(0)
Y = (rng.random(5000) < 0.02).astype(int)
S = np.where(Y == 1, rng.normal(2, 1, 5000), rng.normal(0, 1, 5000))


# ------------------------------------------------------------------ our metrics match scikit-learn

def test_average_precision_matches_sklearn():
    assert average_precision(Y, S) == pytest.approx(average_precision_score(Y, S), abs=1e-9)


def test_roc_auc_matches_sklearn_including_ties():
    s = np.round(S, 1)                                    # many ties
    assert roc_auc(Y, s) == pytest.approx(roc_auc_score(Y, s), abs=1e-9)


def test_recall_at_fpr():
    y = np.array([0] * 1000 + [1] * 10)
    s = np.concatenate([np.arange(1000) / 1000, np.full(10, 0.9995)])
    assert recall_at_fpr(y, s, 0.001) == 1.0             # all fraud above the 1-in-1000 legit cutoff
    assert recall_at_fpr(y, np.zeros(1010), 0.001) == 0.0


def test_thresholds_trade_off_money_and_alerts():
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    s = np.array([.95, .9, .8, .7, .6, .3, .2, .1])
    amount = np.array([50000, 30000, 500, 500, 40, 500, 500, 500])
    th = choose_thresholds(y, s, amount)
    # catching the ₹40 fraud would cost 3 alerts x ₹75 > ₹40, so the review line stops at the big frauds
    assert th.review == pytest.approx(0.9)
    m = evaluate(y, s, amount, th, days=1)
    assert m["recall"] == pytest.approx(2 / 3) and m["money_caught"] == pytest.approx(80000 / 80040)
    assert m["precision"] == 1.0


def test_evaluate_reports_blocking_separately():
    m = evaluate(Y, S, np.full(len(Y), 1000.0), Thresholds(review=1.0, block=3.0), days=10)
    assert m["blocked_recall"] <= m["recall"]
    assert m["alerts_per_day"] == pytest.approx((S >= 1.0).sum() / 10)


# ------------------------------------------------------------------ end-to-end training on a small dataset

def test_training_pipeline_end_to_end(tmp_path, monkeypatch):
    cfg = SimConfig(n_users=700, days=60, seed=21)
    save(Simulator(cfg).run(), tmp_path / "data", cfg)
    monkeypatch.setattr(train_mod, "DOCS", tmp_path / "docs")
    monkeypatch.setattr(train_mod, "MODELS", tmp_path / "models")
    out = train_mod.run(str(tmp_path / "data"), use_mlflow=False)

    res = out["results"]
    assert set(res) == {"Rules (no ML)", "Logistic regression", "Random forest", "XGBoost"}
    assert res["XGBoost"]["pr_auc"] > res["Rules (no ML)"]["pr_auc"]        # ML must beat the rules
    assert res["XGBoost"]["pr_auc"] > 0.3
    champion = json.loads((tmp_path / "models" / "champion.json").read_text())
    card = json.loads((tmp_path / "models" / f"model_card_{champion['version']}.json").read_text())
    assert card["features"] and 0 < card["thresholds"]["review"] <= card["thresholds"]["block"] <= 1
    assert (tmp_path / "docs" / "model_report.md").exists()
    assert (tmp_path / "data" / "features.npz").exists()                     # cached for next time


def test_split_is_strictly_by_time():
    import pandas as pd
    tx = pd.DataFrame({"ts": pd.date_range("2026-09-01", periods=60 * 24, freq="h")})
    m = train_mod.split_masks(tx)
    assert not (m["train"] & m["valid"]).any() and not (m["valid"] & m["test"]).any()
    assert tx.loc[m["train"], "ts"].max() < tx.loc[m["valid"], "ts"].min() < tx.loc[m["test"], "ts"].min()
    assert not m["train"][:7 * 24].any()                                    # warm-up week never trained on
