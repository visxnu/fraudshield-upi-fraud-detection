import json

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from fraudshield import registry
from fraudshield.config import SimConfig
from fraudshield.drift import TIME_TRENDING, feature_drift, level, psi, score_psi
from fraudshield.monitor import should_promote
from fraudshield.simulator import Simulator

rng = np.random.default_rng(1)


# ------------------------------------------------------------------ PSI

def test_psi_is_zero_for_identical_and_large_for_shifted():
    a = rng.normal(0, 1, 20000)
    assert psi(a, rng.normal(0, 1, 20000)) < 0.01
    assert psi(a, rng.normal(1.0, 1, 20000)) > 0.25
    assert level(0.05) == "stable" and level(0.2) == "moderate" and level(0.5) == "major"


def test_psi_handles_binary_features():
    ref = (rng.random(10000) < 0.1).astype(float)
    assert psi(ref, (rng.random(10000) < 0.1).astype(float)) < 0.01
    assert psi(ref, (rng.random(10000) < 0.4).astype(float)) > 0.25


def test_score_psi_works_on_log_odds():
    ref = rng.beta(0.5, 50, 20000)                      # fraud-model-like scores, almost all near 0
    assert score_psi(ref, rng.beta(0.5, 50, 20000)) < 0.05
    assert score_psi(ref, rng.beta(0.5, 10, 20000)) > 0.25


def test_feature_drift_ignores_time_trending_features():
    ref = pd.DataFrame({"payer_history_log": rng.normal(0, 1, 5000), "amount": rng.normal(0, 1, 5000)})
    act = pd.DataFrame({"payer_history_log": rng.normal(5, 1, 5000), "amount": rng.normal(0, 1, 5000)})
    names = [n for n, _ in feature_drift(ref, act)]
    assert "payer_history_log" in TIME_TRENDING and "payer_history_log" not in names


# ------------------------------------------------------------------ registry

def tiny_booster():
    X = rng.normal(size=(200, 3))
    return xgb.train({"objective": "binary:logistic"}, xgb.DMatrix(X, label=(X[:, 0] > 0).astype(int)), 3)


def test_registry_lifecycle(tmp_path):
    b = tiny_booster()
    registry.register(tmp_path, b, {"version": "v1"}, "first", at="day 1")
    registry.promote(tmp_path, "v1", "initial", at="day 1")
    registry.register(tmp_path, b, {"version": "v2"}, "retrain", at="day 9")
    assert registry.load(tmp_path)["models"]["v2"]["status"] == "challenger"
    assert json.loads((tmp_path / "champion.json").read_text())["version"] == "v1"   # challenger isn't live
    registry.promote(tmp_path, "v2", "better in shadow", at="day 16")
    reg = registry.load(tmp_path)
    assert reg["champion"] == "v2" and reg["models"]["v1"]["status"] == "retired"
    assert [e["event"] for e in reg["events"]] == ["registered", "promoted", "registered", "retired", "promoted"]
    registry.register(tmp_path, b, {"version": "v3"}, "retrain", at="day 30")
    registry.reject(tmp_path, "v3", "not better")
    assert registry.load(tmp_path)["models"]["v3"]["status"] == "rejected"
    with pytest.raises(KeyError):
        registry.promote(tmp_path, "nope", "x")


# ------------------------------------------------------------------ promotion rule (business cost)

def test_promotion_requires_lower_business_cost_and_no_worse_ranking():
    champ = {"cost": 70000, "pr_auc": 0.98}
    assert should_promote({"cost": 56000, "pr_auc": 0.987}, champ)          # 20% cheaper, ranks better
    assert not should_promote({"cost": 68000, "pr_auc": 0.99}, champ)       # only 3% cheaper
    assert not should_promote({"cost": 50000, "pr_auc": 0.97}, champ)       # cheaper but ranks worse


# ------------------------------------------------------------------ simulator: tactics change and festival

def test_fraudsters_change_tactics_after_drift_day():
    tx = Simulator(SimConfig(n_users=800, days=60, seed=5, drift_day=30)).run()["transactions"]
    day = (tx["ts"] - tx["ts"].min().normalize()).dt.days
    ato = tx[tx.fraud_type == "account_takeover"]
    attacker_phone = ato["device_id"].str.startswith("X")
    before, after = attacker_phone[day[ato.index] < 30].mean(), attacker_phone[day[ato.index] >= 30].mean()
    assert before > 0.5 and after < 0.35                        # takeovers move to the victim's own phone
    mules_before = set(tx[(tx.is_fraud == 1) & (day < 30)]["payee_vpa"])
    mules_after = set(tx[(tx.is_fraud == 1) & (day >= 30) & (tx.payee_kind == "person")]["payee_vpa"])
    assert len(mules_after - mules_before) > len(mules_after & mules_before)   # mostly fresh mule accounts


def test_festival_week_changes_normal_behaviour():
    tx = Simulator(SimConfig(n_users=500, days=30, seed=6, festival_start=10)).run()["transactions"]
    day = (tx["ts"] - tx["ts"].min().normalize()).dt.days
    normal = tx[tx.is_fraud == 0]
    fest, other = normal[day[normal.index].between(10, 16)], normal[~day[normal.index].between(10, 16)]
    assert (fest.category == "shopping").mean() > 2 * (other.category == "shopping").mean()
    assert len(fest) / 7 > 1.3 * len(other) / 23
