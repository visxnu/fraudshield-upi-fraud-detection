import json
from datetime import timedelta

import numpy as np
import pytest
import xgboost as xgb
from fastapi.testclient import TestClient

from fraudshield import train as train_mod
from fraudshield.api import PAYMENT_FIELDS, create_app
from fraudshield.config import SimConfig
from fraudshield.features import FEATURES
from fraudshield.scoring import Scorer, reason_text, warm_engine
from fraudshield.simulator import Simulator, save

WARM_DAY = 50


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A small dataset and a real trained model, shared by every test in this file."""
    root = tmp_path_factory.mktemp("scoring")
    cfg = SimConfig(n_users=700, days=60, seed=31)
    save(Simulator(cfg).run(), root / "data", cfg)
    mp = pytest.MonkeyPatch()
    mp.setattr(train_mod, "DOCS", root / "docs")
    mp.setattr(train_mod, "MODELS", root / "models")
    train_mod.run(str(root / "data"), use_mlflow=False)
    mp.undo()
    return root


@pytest.fixture
def scorer_and_future(trained):
    engine, future = warm_engine(trained / "data", WARM_DAY)
    return Scorer(trained / "models", engine=engine), future


def user_profile(future, payer):
    last = future[future.payer_id == payer].iloc[0]
    return last


# ------------------------------------------------------------------ scorer

def test_normal_vs_takeover(scorer_and_future):
    scorer, future = scorer_and_future
    normal_row = future[future.is_fraud == 0].iloc[0]
    p = {k: normal_row[k] for k in PAYMENT_FIELDS}
    d_normal = scorer.score(p)
    attack = {**p, "txn_id": "atk", "ts": p["ts"] + timedelta(minutes=1), "payee_vpa": "fast.cash999@ybl",
              "payee_kind": "person", "category": "p2p", "amount": 60000, "device_id": "ATTACKER-PHONE",
              "city": "Delhi" if p["city"] != "Delhi" else "Kochi"}
    d_attack = scorer.score(attack)
    assert d_normal.decision == "allow" and d_normal.reasons == []
    assert d_attack.decision in ("review", "block") and d_attack.score > d_normal.score
    assert any("device" in r for r in d_attack.reasons)


def test_shap_contributions_add_up_to_the_score(scorer_and_future):
    """TreeSHAP property: bias + sum(contributions) = the model's raw output (log-odds)."""
    scorer, future = scorer_and_future
    f = scorer.engine.features({k: future.iloc[5][k] for k in PAYMENT_FIELDS})
    x = np.array([[f[n] for n in FEATURES]], dtype=np.float32)
    dm = xgb.DMatrix(x, feature_names=FEATURES)
    contribs = scorer.booster.predict(dm, pred_contribs=True, iteration_range=scorer.iteration_range)[0]
    margin = scorer.booster.predict(dm, output_margin=True, iteration_range=scorer.iteration_range)[0]
    assert contribs.sum() == pytest.approx(margin, abs=1e-4)


def test_live_scores_equal_offline_scores(trained, scorer_and_future):
    """The API path and the training path must give the same score for the same payment (no skew)."""
    scorer, future = scorer_and_future
    z = np.load(trained / "data" / "features.npz")
    rows = future.head(300)
    live = np.array([scorer.score({k: r[k] for k in PAYMENT_FIELDS}, explain="never").score
                     for r in rows.to_dict("records")])
    offline = scorer.booster.inplace_predict(z["X"][rows.index.to_numpy()], iteration_range=scorer.iteration_range)
    np.testing.assert_allclose(live, offline, atol=1e-4)


def test_explanations_only_when_flagged_by_default(scorer_and_future):
    scorer, future = scorer_and_future
    p = {k: future.iloc[0][k] for k in PAYMENT_FIELDS}
    suspicious = {**p, "amount": 90000, "device_id": "NEW", "payee_vpa": "x@ybl", "payee_kind": "person",
                  "category": "p2p"}
    for payment in (p, suspicious):
        default = scorer.score(payment, update=False)
        forced = scorer.score(payment, explain="always", update=False)
        if default.decision == "allow":
            assert default.reasons == [] and default.contributions == {}       # skipped to save time
        else:
            assert default.reasons                                              # flagged -> always explained
        assert forced.score == default.score
    assert scorer.score(suspicious, explain="always", update=False).contributions   # SHAP ran


def test_decision_thresholds(scorer_and_future):
    scorer, _ = scorer_and_future
    assert scorer.decide(scorer.block) == "block"
    assert scorer.decide(scorer.review) == "review"
    assert scorer.decide(scorer.review * 0.99) == "allow"


def test_model_and_code_must_agree_on_features(trained, tmp_path):
    card_path = next((trained / "models").glob("model_card_*.json"))
    card = json.loads(card_path.read_text())
    card["features"] = card["features"][:-1]
    (tmp_path / card_path.name).write_text(json.dumps(card))
    (tmp_path / "champion.json").write_text(json.dumps({"version": card["version"]}))
    with pytest.raises(RuntimeError, match="different feature list"):
        Scorer(tmp_path)


@pytest.mark.parametrize("name, value, expected", [
    ("txns_10m", 4, "4 payments in the previous 10 minutes"),
    ("small_txns_1h", 5, "5 tiny 'test' payments"),
    ("payee_payers_24h", 12, "12 different people in 24 h"),
    ("merchant_registered_days", 3, "registered only 3 days ago"),
    ("city_away", 1, "outside the user's usual city"),
])
def test_reason_sentences(name, value, expected):
    f = {n: 0.0 for n in FEATURES} | {name: value, "amount_vs_median": 1.0}
    assert expected in reason_text(name, f, 1000)


# ------------------------------------------------------------------ HTTP API

@pytest.fixture
def client(scorer_and_future):
    scorer, future = scorer_and_future
    rows = future[PAYMENT_FIELDS + ["is_fraud", "fraud_type"]].to_dict("records")
    return TestClient(create_app(scorer=scorer, replay_rows=rows, api_key="test-key"))


AUTH = {"X-API-Key": "test-key"}
EXAMPLE = {"payer_id": "U00001", "payee_vpa": "someone@ybl", "payee_kind": "person", "category": "p2p",
           "amount": 1200, "device_id": "D00001a", "city": "Kochi", "app": "GPay"}


def test_health_and_model(client):
    assert client.get("/health").json()["status"] == "ok"
    m = client.get("/model").json()
    assert m["n_features"] == len(FEATURES) and 0 < m["thresholds"]["review"] <= m["thresholds"]["block"]


def test_score_requires_api_key_and_valid_input(client):
    assert client.post("/score", json=EXAMPLE).status_code == 401
    assert client.post("/score", json={**EXAMPLE, "amount": 200_000}, headers=AUTH).status_code == 422
    assert client.post("/score", json={**EXAMPLE, "category": "casino"}, headers=AUTH).status_code == 422
    r = client.post("/score", json=EXAMPLE, headers=AUTH)
    assert r.status_code == 200 and r.json()["decision"] in ("allow", "review", "block")
    assert r.json()["txn_id"].startswith("api-")


def test_replay_stats_and_recent_decisions(client):
    out = client.post("/demo/replay", json={"count": 2000}, headers=AUTH).json()
    assert out["scored"] == 2000
    stats = client.get("/stats").json()
    assert stats["total"] == 2000 and stats["latency_ms"]["p99"] > 0
    acc = stats["replay_accuracy"]
    assert acc["fraud_caught"] + acc["fraud_missed"] > 0
    flagged = client.get("/decisions", params={"only_flagged": True, "limit": 500}).json()
    assert all(d["decision"] != "allow" and d["reasons"] for d in flagged)
    assert len(client.get("/decisions", params={"limit": 10}).json()) == 10
