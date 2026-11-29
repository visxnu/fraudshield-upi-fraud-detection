"""Streaming feature engine: the SAME code computes features for training and for live scoring.

    engine = FeatureEngine(merchant_registry)
    for txn in transactions_in_time_order:
        x = engine.features(txn)     # 1. read state  -> features use ONLY the past
        engine.update(txn)           # 2. then learn from this transaction

Why streaming instead of pandas group-bys?
  * No training/serving skew: Phase 3's API calls exactly these two methods, so the model
    sees identical numbers in production and in training.
  * No leakage by construction: features are computed BEFORE the transaction is added to
    the state, so nothing from the present or future can leak in.

Three families of features:
  payer   - is this normal for THIS user? (amount vs their usual, new device, new payee, bursts)
  payee   - is the RECEIVER suspicious? (many strangers paying it recently, brand-new account/shop)
  context - time of day, category, channel
"""
import math
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

MIN, HOUR, DAY = 60, 3600, 86400
FEATURE_VERSION = 4      # bump whenever a feature's definition changes, so cached feature tables are rebuilt
DEVICE_AGE_CAP_H = 168   # "is this device less than a week old?" Older devices are all equally trusted
CATEGORIES = ["grocery", "food", "fuel", "shopping", "p2p", "utilities", "recharge", "electronics"]

FEATURES = [
    # context
    "log_amount", "hour", "is_night", "is_weekend", "payee_is_merchant",
    *[f"cat_{c}" for c in CATEGORIES],
    # payer behaviour. (payer_age_days is computed but NOT a model input: in a simulation where everyone
    # "joins" on day 1 it just measures time since the start, so production values always exceed the
    # training range. Found by the Phase 4 drift monitor: PSI 8.3 every week.)
    "payer_history_log", "amount_vs_median", "amount_vs_max", "amount_zscore",
    "log_secs_since_last", "txns_10m", "txns_1h", "txns_24h", "log_amount_1h", "log_amount_24h", "small_txns_1h",
    "device_new", "device_age_hours", "devices_7d", "payee_new_for_payer", "payee_times_paid_log",
    "city_away", "app_unusual",
    # payee (receiver) network
    "payee_age_days", "merchant_registered_days", "payee_payers_24h", "payee_payers_7d",
    "payee_first_time_share_7d", "log_payee_inflow_24h",
]

# Human-readable phrasing, used for explanations in Phase 3
DESCRIPTIONS = {
    "amount_vs_median": "amount vs this user's usual", "amount_vs_max": "amount vs this user's largest payment",
    "amount_zscore": "how unusual the amount is", "device_new": "new device", "device_age_hours": "device age",
    "payee_new_for_payer": "first payment to this payee", "txns_10m": "payments in last 10 min",
    "txns_1h": "payments in last hour", "small_txns_1h": "tiny 'test' payments in last hour",
    "city_away": "away from usual city", "is_night": "night time (0-5 am)", "hour": "time of day",
    "payee_payers_24h": "people paying this payee in last 24 h", "payee_payers_7d": "people paying this payee in 7 days",
    "payee_first_time_share_7d": "share of payee's payers who are first-timers",
    "payee_age_days": "how new the payee account is", "merchant_registered_days": "how recently the merchant registered",
    "log_amount": "amount", "app_unusual": "unusual app", "log_secs_since_last": "time since previous payment",
    "log_amount_1h": "total paid in last hour", "log_amount_24h": "total paid in last 24 h",
    "devices_7d": "devices used in 7 days", "payer_history_log": "length of payment history",
    "payee_times_paid_log": "times this user paid this payee before", "log_payee_inflow_24h": "money received by payee in 24 h",
    "payer_age_days": "how long we've known this user",
}


@dataclass
class PayerState:
    first_ts: float
    count: int = 0
    last_ts: float | None = None
    amounts: deque = field(default_factory=lambda: deque(maxlen=50))       # recent amounts
    recent: deque = field(default_factory=deque)                            # (ts, amount) in last 24 h
    devices: dict = field(default_factory=dict)                             # device -> first seen ts
    device_last: dict = field(default_factory=dict)                         # device -> last seen ts
    payees: Counter = field(default_factory=Counter)
    cities: Counter = field(default_factory=Counter)
    apps: Counter = field(default_factory=Counter)


@dataclass
class PayeeState:
    first_ts: float
    count: int = 0
    payers: set = field(default_factory=set)                                # everyone who ever paid
    recent: deque = field(default_factory=deque)                            # (ts, payer, first_time, amount) 7 d


def _ts(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return pd.Timestamp(value).timestamp()


class FeatureEngine:
    def __init__(self, merchant_registry: dict[str, datetime] | None = None):
        """merchant_registry: merchant VPA -> onboarding date (data a bank legitimately has)."""
        self.registry = {k: _ts(v) for k, v in (merchant_registry or {}).items()}
        self.payers: dict[str, PayerState] = {}
        self.payees: dict[str, PayeeState] = {}

    # ------------------------------------------------------------------ read (no side effects)
    def features(self, txn: dict) -> dict[str, float]:
        t, amount = _ts(txn["ts"]), float(txn["amount"])
        # timestamps are naive local (IST) wall-clock times; numbers are read back the same way
        dt = txn["ts"] if isinstance(txn["ts"], datetime) else datetime.fromtimestamp(t, timezone.utc).replace(tzinfo=None)
        p = self.payers.get(txn["payer_id"])
        q = self.payees.get(txn["payee_vpa"])
        f: dict[str, float] = {
            "log_amount": math.log1p(amount), "hour": dt.hour, "is_night": float(dt.hour < 6),
            "is_weekend": float(dt.weekday() >= 5), "payee_is_merchant": float(txn["payee_kind"] == "merchant"),
        }
        for c in CATEGORIES:
            f[f"cat_{c}"] = float(txn["category"] == c)

        # ---- payer: compare with this user's own past
        if p is None or p.count == 0:
            f.update(payer_history_log=0.0, payer_age_days=0.0, amount_vs_median=1.0, amount_vs_max=1.0,
                     amount_zscore=0.0, log_secs_since_last=math.log1p(30 * DAY), txns_10m=0, txns_1h=0, txns_24h=0,
                     log_amount_1h=0.0, log_amount_24h=0.0, small_txns_1h=0, device_new=0.0, device_age_hours=0.0,
                     devices_7d=1, payee_new_for_payer=1.0, payee_times_paid_log=0.0, city_away=0.0, app_unusual=0.0)
        else:
            past = np.fromiter(p.amounts, float)
            logs = np.log1p(past)
            recent = [(ts, a) for ts, a in p.recent if t - ts <= DAY]
            device_first = p.devices.get(txn["device_id"])
            f.update(
                payer_history_log=math.log1p(p.count),
                payer_age_days=(t - p.first_ts) / DAY,
                amount_vs_median=amount / max(1.0, float(np.median(past))),
                amount_vs_max=amount / max(1.0, float(past.max())),
                amount_zscore=(math.log1p(amount) - logs.mean()) / (logs.std() + 0.25),
                log_secs_since_last=math.log1p(max(0.0, t - p.last_ts)),
                txns_10m=sum(t - ts <= 10 * MIN for ts, _ in recent),
                txns_1h=sum(t - ts <= HOUR for ts, _ in recent),
                txns_24h=len(recent),
                log_amount_1h=math.log1p(sum(a for ts, a in recent if t - ts <= HOUR)),
                log_amount_24h=math.log1p(sum(a for _, a in recent)),
                small_txns_1h=sum(t - ts <= HOUR and a <= 10 for ts, a in recent),
                device_new=float(device_first is None),
                device_age_hours=0.0 if device_first is None else min(DEVICE_AGE_CAP_H, (t - device_first) / HOUR),
                devices_7d=1 + sum(1 for d, last in p.device_last.items()
                                   if d != txn["device_id"] and t - last <= 7 * DAY),
                payee_new_for_payer=float(p.payees[txn["payee_vpa"]] == 0),
                payee_times_paid_log=math.log1p(p.payees[txn["payee_vpa"]]),
                city_away=float(txn["city"] != p.cities.most_common(1)[0][0]),
                app_unusual=float(txn["app"] != p.apps.most_common(1)[0][0]),
            )

        # ---- payee: who is receiving the money?
        reg = self.registry.get(txn["payee_vpa"])
        f["merchant_registered_days"] = -1.0 if reg is None else min(2000.0, max(0.0, (t - reg) / DAY))
        if q is None:
            f.update(payee_age_days=0.0, payee_payers_24h=0, payee_payers_7d=0, payee_first_time_share_7d=1.0,
                     log_payee_inflow_24h=0.0)
        else:
            week = [(ts, payer, first, a) for ts, payer, first, a in q.recent if t - ts <= 7 * DAY]
            day = [r for r in week if t - r[0] <= DAY]
            f.update(
                payee_age_days=min(365.0, (t - q.first_ts) / DAY),
                payee_payers_24h=len({r[1] for r in day}),
                payee_payers_7d=len({r[1] for r in week}),
                payee_first_time_share_7d=(sum(r[2] for r in week) / len(week)) if week else 1.0,
                log_payee_inflow_24h=math.log1p(sum(r[3] for r in day)),
            )
        return f

    # ------------------------------------------------------------------ write
    def update(self, txn: dict) -> None:
        t, amount = _ts(txn["ts"]), float(txn["amount"])
        payer, payee = txn["payer_id"], txn["payee_vpa"]

        p = self.payers.get(payer)
        if p is None:
            p = self.payers[payer] = PayerState(first_ts=t)
        p.count += 1
        p.last_ts = t
        p.amounts.append(amount)
        p.recent.append((t, amount))
        while p.recent and t - p.recent[0][0] > DAY:
            p.recent.popleft()
        p.devices.setdefault(txn["device_id"], t)
        p.device_last[txn["device_id"]] = t
        p.payees[payee] += 1
        p.cities[txn["city"]] += 1
        p.apps[txn["app"]] += 1

        q = self.payees.get(payee)
        if q is None:
            q = self.payees[payee] = PayeeState(first_ts=t)
        q.count += 1
        q.recent.append((t, payer, payer not in q.payers, amount))
        q.payers.add(payer)
        while q.recent and t - q.recent[0][0] > 7 * DAY:
            q.recent.popleft()

    def process(self, txn: dict) -> dict[str, float]:
        """Features for this transaction, then remember it (the live-scoring call pattern)."""
        x = self.features(txn)
        self.update(txn)
        return x


def build_feature_table(tx: pd.DataFrame, merchants: pd.DataFrame | None = None) -> pd.DataFrame:
    """Replay history through the engine: one feature row per transaction, in time order."""
    registry = {} if merchants is None else dict(zip(merchants["vpa"], pd.to_datetime(merchants["onboarded"])))
    engine = FeatureEngine(registry)
    cols = ["ts", "payer_id", "payee_vpa", "payee_kind", "category", "amount", "device_id", "city", "app"]
    rows = [engine.process(r) for r in tx[cols].to_dict("records")]
    out = pd.DataFrame(rows, columns=FEATURES, index=tx.index)
    return out.astype("float32")
