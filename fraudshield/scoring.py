"""Real-time scoring: one payment in, a decision and its reasons out, in a few milliseconds.

    payment ──► FeatureEngine.features()   (same code as training: no skew)
            ──► XGBoost score (0..1)
            ──► decision: allow | review | block   (thresholds from the model card)
            ──► reasons:  SHAP contributions, turned into plain sentences
            ──► FeatureEngine.update()     (remember this payment for the next ones)

Explanations use XGBoost's built-in TreeSHAP (`pred_contribs=True`): for each feature, how
much it pushed THIS payment's score up or down. They are exact for tree models and need no
extra library. They cost more than a prediction, so by default they are computed only for
review/block decisions, which are exactly the payments an analyst or customer will ask "why?" about.
"""
import json
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from .features import DESCRIPTIONS, FEATURES, FeatureEngine

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


@dataclass
class Decision:
    txn_id: str
    score: float
    decision: str                       # allow | review | block
    reasons: list[str] = field(default_factory=list)
    contributions: dict[str, float] = field(default_factory=dict)
    model_version: str = ""
    latency_ms: float = 0.0


def reason_text(name: str, f: dict[str, float], amount: float) -> str:
    """Turn one feature into a sentence a customer-support agent could read out."""
    v = f[name]
    if name in ("amount_vs_median", "amount_vs_max", "amount_zscore"):
        return f"amount ₹{amount:,.0f} is {f['amount_vs_median']:.0f}× this user's usual"
    if name in ("device_new", "device_age_hours", "devices_7d"):
        if f["device_new"]:
            return "payment from a device never seen for this user"
        if f["device_age_hours"] < 1:
            return "device first used less than an hour ago"
        return (f"device first used {f['device_age_hours']:.0f} h ago" if f["device_age_hours"] < 72
                else f"{int(f['devices_7d'])} different devices used in the last 7 days")
    if name in ("payee_new_for_payer", "payee_times_paid_log"):
        return "first payment to this payee" if f["payee_new_for_payer"] else "rarely-paid payee"
    if name == "txns_10m":
        return f"{int(v)} payments in the previous 10 minutes"
    if name == "txns_1h":
        return f"{int(v)} payments in the previous hour"
    if name == "small_txns_1h":
        return f"{int(v)} tiny 'test' payments (₹10 or less) in the last hour"
    if name in ("log_amount_1h", "log_amount_24h"):
        window = "hour" if name.endswith("1h") else "24 hours"
        return f"₹{math.expm1(v):,.0f} already paid in the last {window}"
    if name in ("payee_payers_24h", "payee_payers_7d"):
        who = "1 person" if int(v) == 1 else f"{int(v)} different people"
        return f"payee received money from {who} in {'24 h' if name.endswith('24h') else '7 days'}"
    if name == "log_payee_inflow_24h":
        return f"payee received ₹{math.expm1(v):,.0f} in the last 24 h"
    if name == "payee_first_time_share_7d":
        return f"{v:.0%} of this payee's recent payers had never paid it before"
    if name == "payee_age_days":
        return f"payee account first seen {v:.0f} days ago" if v >= 1 else "payee account seen for the first time today"
    if name == "merchant_registered_days":
        return f"merchant registered only {v:.0f} days ago" if v >= 0 else "payee is a person, not a registered merchant"
    if name == "city_away":
        return "payment from outside the user's usual city"
    if name == "app_unusual":
        return "payment from an app this user doesn't usually use"
    if name in ("is_night", "hour"):
        return f"made at {int(f['hour']):02d}:00, unusual hours"
    if name == "log_secs_since_last":
        secs = math.expm1(v)
        return f"only {secs / 60:.0f} min after the previous payment" if secs < 3600 else "long gap since the previous payment"
    if name == "log_amount":
        # SHAP says the amount pushed the score UP, but that can mean tiny (card-testing) as well as large
        return (f"tiny ₹{amount:,.0f} payment, typical of testing whether an account works" if amount <= 10
                else f"unusually large amount: ₹{amount:,.0f}")
    if name.startswith("cat_"):
        return f"{name[4:]} payment, a category often used in this kind of fraud"
    if name == "payer_history_log":
        n = math.expm1(v)
        return f"user has only {n:.0f} payments on record" if n < 20 else "pattern unusual for an established user"
    if name in ("is_weekend", "payee_is_merchant"):
        return "payment context unusual for this user"
    return DESCRIPTIONS.get(name, name.replace("_", " "))


class Scorer:
    def __init__(self, model_dir: Path = MODELS, version: str | None = None, engine: FeatureEngine | None = None):
        version = version or json.loads((model_dir / "champion.json").read_text())["version"]
        self.card = json.loads((model_dir / f"model_card_{version}.json").read_text())
        if self.card["features"] != FEATURES:
            raise RuntimeError("model was trained with a different feature list than this code computes")
        self.version = version
        self.booster = xgb.Booster()
        self.booster.load_model(model_dir / self.card["model_file"])
        self.iteration_range = (0, self.card["best_iteration"] + 1)
        self.review = self.card["thresholds"]["review"]
        self.block = self.card["thresholds"]["block"]
        self.engine = engine or FeatureEngine()
        self._lock = threading.Lock()        # the engine's state is shared; one payment at a time per process

    def decide(self, score: float) -> str:
        return "block" if score >= self.block else "review" if score >= self.review else "allow"

    def explain(self, x: np.ndarray, f: dict[str, float], amount: float, top: int = 3) -> tuple[list[str], dict]:
        contribs = self.booster.predict(xgb.DMatrix(x, feature_names=FEATURES), pred_contribs=True,
                                        iteration_range=self.iteration_range)[0][:-1]       # last column = bias
        order = np.argsort(-contribs)
        reasons, seen, used = [], set(), {}
        for i in order:
            if contribs[i] <= 0.05 or len(reasons) >= top:
                break
            text = reason_text(FEATURES[i], f, amount)
            if text not in seen:                      # related features (e.g. device_new + device age) share one sentence
                seen.add(text)
                reasons.append(text)
            used[FEATURES[i]] = round(float(contribs[i]), 3)
        return reasons, used

    def score(self, txn: dict, explain: str = "flagged", update: bool = True) -> Decision:
        """explain: 'flagged' (review/block only), 'always', or 'never'."""
        t0 = time.perf_counter()
        with self._lock:
            f = self.engine.features(txn)
            x = np.array([[f[name] for name in FEATURES]], dtype=np.float32)
            s = float(self.booster.inplace_predict(x, iteration_range=self.iteration_range)[0])
            decision = self.decide(s)
            reasons, contribs = ([], {})
            if explain == "always" or (explain == "flagged" and decision != "allow"):
                reasons, contribs = self.explain(x, f, float(txn["amount"]))
            if update:
                # every ATTEMPT updates the state, even blocked ones: a burst of blocked attempts is itself a signal
                self.engine.update(txn)
        return Decision(txn_id=str(txn.get("txn_id", "")), score=round(s, 5), decision=decision, reasons=reasons,
                        contributions=contribs, model_version=self.version,
                        latency_ms=round((time.perf_counter() - t0) * 1000, 3))


def warm_engine(data_dir: Path, until_day: int, merchants: pd.DataFrame | None = None) -> tuple[FeatureEngine, pd.DataFrame]:
    """Replay history up to `until_day` so live scoring starts with every user's past behaviour.
    Returns the warmed engine and the remaining (future) transactions, useful for replay demos."""
    from .simulator import load_transactions

    tx = load_transactions(data_dir)
    if merchants is None:
        merchants = pd.read_csv(data_dir / "merchants.csv.gz")
    engine = FeatureEngine(dict(zip(merchants["vpa"], pd.to_datetime(merchants["onboarded"]))))
    cutoff = tx["ts"].min().normalize() + pd.Timedelta(days=until_day)
    past = tx[tx["ts"] < cutoff]
    cols = ["ts", "payer_id", "payee_vpa", "payee_kind", "category", "amount", "device_id", "city", "app"]
    for r in past[cols].to_dict("records"):
        engine.update(r)
    return engine, tx[tx["ts"] >= cutoff]
