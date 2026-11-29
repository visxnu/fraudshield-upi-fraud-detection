from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from fraudshield.config import SimConfig
from fraudshield.features import FEATURES, FeatureEngine, build_feature_table
from fraudshield.simulator import Simulator

T0 = datetime(2026, 10, 1, 12, 0)


def txn(minutes=0, payer="U1", payee="shop@ok", amount=500, device="D1", city="Kochi", app="GPay",
        kind="merchant", category="grocery"):
    return {"ts": T0 + timedelta(minutes=minutes), "payer_id": payer, "payee_vpa": payee, "payee_kind": kind,
            "category": category, "amount": amount, "device_id": device, "city": city, "app": app}


def history(engine, n=20):
    for i in range(n):                                   # a normal user: ₹500 groceries, one a day
        engine.process(txn(minutes=-(n - i) * 24 * 60))


# ------------------------------------------------------------------ the most important property: no leakage

def test_features_never_see_the_present_or_future():
    """Adding later transactions must not change an earlier transaction's features."""
    cfg = SimConfig(n_users=150, days=15, seed=3)
    tx = Simulator(cfg).run()["transactions"]
    cut = len(tx) // 2
    full = build_feature_table(tx)
    prefix = build_feature_table(tx.iloc[:cut])
    pd.testing.assert_frame_equal(full.iloc[:cut], prefix)


def test_features_do_not_include_the_transaction_itself():
    e = FeatureEngine()
    first = e.process(txn())
    assert first["payer_history_log"] == 0 and first["payee_payers_7d"] == 0
    second = e.features(txn(minutes=1))
    assert second["txns_10m"] == 1                       # sees the first payment, not itself


def test_batch_and_live_paths_give_identical_features():
    """Training (build_feature_table) and serving (engine.process) must agree exactly: no skew."""
    cfg = SimConfig(n_users=100, days=12, seed=4)
    tx = Simulator(cfg).run()["transactions"]
    batch = build_feature_table(tx)
    live = FeatureEngine()
    cols = ["ts", "payer_id", "payee_vpa", "payee_kind", "category", "amount", "device_id", "city", "app"]
    rows = [live.process(r) for r in tx[cols].to_dict("records")]
    np.testing.assert_allclose(pd.DataFrame(rows, columns=FEATURES).to_numpy(np.float32), batch.to_numpy())


# ------------------------------------------------------------------ individual features behave as described

def test_account_takeover_pattern_lights_up():
    e = FeatureEngine()
    history(e)
    f = e.features(txn(payee="mule@ybl", kind="person", category="p2p", amount=40000, device="X9", city="Delhi"))
    assert f["device_new"] == 1 and f["device_age_hours"] == 0
    assert f["payee_new_for_payer"] == 1 and f["city_away"] == 1
    assert f["amount_vs_median"] == pytest.approx(80)


def test_burst_and_test_payments_are_counted():
    e = FeatureEngine()
    history(e)
    for i in range(4):
        e.process(txn(minutes=i, payee="fake@ok", amount=5))
    f = e.features(txn(minutes=5, payee="mule@ybl", amount=20000))
    assert f["txns_10m"] == 4 and f["small_txns_1h"] == 4
    assert f["log_amount_1h"] == pytest.approx(np.log1p(20))


def test_payee_network_features():
    e = FeatureEngine()
    for i in range(6):                                    # six different people pay a new account today
        e.process(txn(minutes=i * 30, payer=f"U{i}", payee="mule@ybl", kind="person", category="p2p"))
    f = e.features(txn(minutes=300, payer="U99", payee="mule@ybl", kind="person", category="p2p"))
    assert f["payee_payers_24h"] == 6
    assert f["payee_first_time_share_7d"] == 1.0          # every payer was a first-timer
    assert f["payee_age_days"] < 1


def test_merchant_registry_age():
    e = FeatureEngine({"newshop@ok": T0 - timedelta(days=3), "oldshop@ok": T0 - timedelta(days=900)})
    assert e.features(txn(payee="newshop@ok"))["merchant_registered_days"] == pytest.approx(3)
    assert e.features(txn(payee="oldshop@ok"))["merchant_registered_days"] == pytest.approx(900)
    assert e.features(txn(payee="friend@ok", kind="person"))["merchant_registered_days"] == -1


def test_old_state_expires():
    e = FeatureEngine()
    e.process(txn())
    later = e.features(txn(minutes=2 * 24 * 60))
    assert later["txns_24h"] == 0 and later["log_amount_24h"] == 0
