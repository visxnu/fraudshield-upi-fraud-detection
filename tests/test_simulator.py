import numpy as np
import pandas as pd
import pytest

from fraudshield.config import UPI_LIMIT, SimConfig
from fraudshield.report import auc, simple_signals
from fraudshield.simulator import Simulator, load_transactions, save

CFG = SimConfig(n_users=600, days=30, seed=11)


@pytest.fixture(scope="module")
def result():
    return Simulator(CFG).run()


@pytest.fixture(scope="module")
def tx(result):
    return result["transactions"]


# ------------------------------------------------------------------ basic integrity

def test_schema_and_integrity(tx):
    assert list(tx.columns) == ["txn_id", "ts", "payer_id", "payer_vpa", "payee_vpa", "payee_kind", "category",
                                "amount", "device_id", "city", "app", "is_fraud", "fraud_type", "incident_id"]
    assert tx["txn_id"].is_unique
    assert tx["ts"].is_monotonic_increasing
    assert tx["amount"].between(1, UPI_LIMIT).all()
    assert tx["ts"].min() >= CFG.start and tx["ts"].max() < CFG.start + pd.Timedelta(days=CFG.days)


def test_labels_are_consistent(tx):
    fraud = tx["is_fraud"] == 1
    assert (fraud == tx["fraud_type"].ne("")).all()
    assert (fraud == tx["incident_id"].ge(0)).all()


def test_deterministic_with_seed(tx):
    again = Simulator(CFG).run()["transactions"]
    pd.testing.assert_frame_equal(tx, again)
    other = Simulator(SimConfig(n_users=600, days=30, seed=12)).run()["transactions"]
    assert len(other) != len(tx) or not other["amount"].equals(tx["amount"])


# ------------------------------------------------------------------ fraud properties

def test_fraud_rate_close_to_target(tx):
    assert 0.0045 <= tx["is_fraud"].mean() <= 0.0065


def test_all_scenarios_present_and_after_warmup(tx):
    fraud = tx[tx.is_fraud == 1]
    assert set(fraud["fraud_type"]) == set(CFG.scenario_mix)
    assert fraud["ts"].min() >= CFG.start + pd.Timedelta(days=CFG.warmup_days)


def test_scenarios_behave_as_designed(result, tx):
    mules = set(result["truth"]["mules"])
    fakes = set(result["truth"]["fake_merchants"])
    ato = tx[tx.fraud_type == "account_takeover"]
    attacker_phone = ato["device_id"].str.startswith("X")
    assert attacker_phone.mean() > 0.5                           # mostly the attacker's own phone ...
    assert (~attacker_phone).any()                               # ... some via remote access on the victim's
    assert ato["payee_vpa"].isin(mules).all()
    assert not (tx["payer_vpa"] == tx["payee_vpa"]).any()        # nobody pays themselves
    se = tx[tx.fraud_type == "social_engineering"]
    assert se["device_id"].str.startswith("D").all()            # victim's own phone
    assert tx.loc[tx.fraud_type == "fake_merchant", "payee_vpa"].isin(fakes).all()
    ttd = tx[tx.fraud_type == "test_then_drain"]
    assert (ttd["amount"] <= 10).any() and (ttd["amount"] >= 5000).any()


def test_mules_collect_from_many_victims(result, tx):
    per_mule = tx[tx.is_fraud == 1].groupby("payee_vpa")["payer_id"].nunique()
    assert per_mule.max() >= 2          # the "many strangers pay this account" pattern exists


def test_hard_cases_exist(result, tx):
    """v2 realism: rented mules look like normal accounts; some fake shops are old, hijacked merchants."""
    users = set(result["users"]["vpa"])
    rented = [m for m in result["truth"]["mules"] if m in users]
    assert rented and tx.loc[tx.is_fraud == 0, "payee_vpa"].isin(rented).any()   # also receive normal payments
    merchants = result["merchants"].set_index("vpa")
    fake_onboarded = merchants.loc[result["truth"]["fake_merchants"], "onboarded"]
    assert (fake_onboarded < CFG.start).any()                                    # hijacked established shops
    normal_new_shop = merchants[merchants["onboarded"] >= CFG.start].index.difference(result["truth"]["fake_merchants"])
    assert tx.loc[tx.is_fraud == 0, "payee_vpa"].isin(normal_new_shop).any()     # legit grand openings


# ------------------------------------------------------------------ realism: normal users ALSO look unusual sometimes

def test_legitimate_noise_exists(result, tx):
    normal = tx[tx.is_fraud == 0]
    users = result["users"].set_index("user_id")
    assert normal["device_id"].str.endswith("b").any()                         # people get new phones
    assert normal["device_id"].str.startswith("T").any()                       # ... and use tablets
    assert (normal["city"] != normal["payer_id"].map(users["home_city"])).any()  # people travel
    assert (normal["amount"] >= 10000).sum() >= 20                               # big legit payments
    assert (normal["ts"].dt.hour < 6).mean() > 0.01                              # some night-owls


def test_no_single_signal_gives_fraud_away(tx):
    sig = simple_signals(tx)
    y = tx["is_fraud"].to_numpy()
    for name in sig.columns:
        assert auc(sig[name].to_numpy(dtype=float), y) < 0.95, name


# ------------------------------------------------------------------ helpers

def test_auc_matches_definition():
    y = np.array([0, 0, 1, 1])
    assert auc(np.array([0.1, 0.4, 0.35, 0.8]), y) == 0.75
    assert auc(np.array([1, 2, 3, 4]), y) == 1.0
    assert auc(np.array([5, 5, 5, 5]), y) == 0.5          # ties = coin flip


def test_save_and_load_roundtrip(result, tmp_path):
    save(result, tmp_path, CFG)
    loaded = load_transactions(tmp_path)
    assert len(loaded) == len(result["transactions"])
    assert loaded["is_fraud"].sum() == result["transactions"]["is_fraud"].sum()
    assert (tmp_path / "truth.json").exists()
