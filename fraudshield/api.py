"""Real-time fraud scoring API.

    .\\.venv\\Scripts\\python.exe -m uvicorn fraudshield.api:create_app --factory --port 8000
    open http://127.0.0.1:8000/docs

    POST /score                {payment}  -> {score, decision, reasons, latency_ms, model_version}
    GET  /model                model card: version, thresholds, test metrics
    GET  /stats                decisions so far, latency p50/p95/p99
    GET  /decisions            recent decisions (for the dashboard in Phase 5)
    POST /demo/replay          score the next N historical payments (a live-traffic demo)

Settings (environment variables):
    DATA_DIR=data          history to warm up from (the simulator's output)
    WARM_UNTIL_DAY=50      replay days 1..50 at startup; days 51+ are "the future" for the replay demo
    API_KEY=...            if set, /score and /demo require the header X-API-Key
"""
import hmac
import os
import time
import uuid
from collections import Counter, deque
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

from .features import CATEGORIES
from .scoring import MODELS, Scorer, warm_engine

PAYMENT_FIELDS = ["txn_id", "ts", "payer_id", "payee_vpa", "payee_kind", "category", "amount", "device_id", "city", "app"]


class Payment(BaseModel):
    txn_id: str | None = Field(default=None, max_length=64)
    ts: datetime | None = Field(default=None, description="defaults to now")
    payer_id: str = Field(min_length=1, max_length=64)
    payee_vpa: str = Field(min_length=3, max_length=128)
    payee_kind: Literal["person", "merchant"]
    category: Literal[tuple(CATEGORIES)]  # type: ignore[valid-type]
    amount: int = Field(ge=1, le=100_000, description="₹, UPI per-transaction limit applies")
    device_id: str = Field(min_length=1, max_length=64)
    city: str = Field(min_length=1, max_length=64)
    app: str = Field(min_length=1, max_length=32)

    model_config = {"json_schema_extra": {"examples": [{
        "payer_id": "U00042", "payee_vpa": "unknown.person123@ybl", "payee_kind": "person", "category": "p2p",
        "amount": 45000, "device_id": "NEW-PHONE-1", "city": "Delhi", "app": "Paytm"}]}}


class DecisionOut(BaseModel):
    txn_id: str
    score: float
    decision: Literal["allow", "review", "block"]
    reasons: list[str]
    model_version: str
    latency_ms: float


class ReplayIn(BaseModel):
    count: int = Field(default=100, ge=1, le=5000)


def create_app(scorer: Scorer | None = None, replay_rows: list[dict] | None = None, api_key: str | None = None) -> FastAPI:
    started = time.time()
    if scorer is None:
        data_dir = Path(os.getenv("DATA_DIR", "data"))
        engine, future = warm_engine(data_dir, int(os.getenv("WARM_UNTIL_DAY", "50")))
        scorer = Scorer(MODELS, engine=engine)
        replay_rows = future[PAYMENT_FIELDS + ["is_fraud", "fraud_type"]].to_dict("records")
    api_key = api_key if api_key is not None else os.getenv("API_KEY", "")
    replay = deque(replay_rows or [])
    recent: deque = deque(maxlen=2000)
    latencies: deque = deque(maxlen=5000)
    counts: Counter = Counter()
    truth: Counter = Counter()          # replay only: we know the labels, so we can show live precision/recall

    app = FastAPI(title="FraudShield scoring API", version=scorer.version)

    def check_key(x_api_key: str = Header(default="")) -> None:
        if api_key and not hmac.compare_digest(x_api_key, api_key):
            raise HTTPException(401, "Missing or invalid X-API-Key.")

    def record(payment: dict, d, label: int | None = None, fraud_type: str = "") -> None:
        counts[d.decision] += 1
        latencies.append(d.latency_ms)
        if label is not None:
            truth[("fraud" if label else "legit", "flagged" if d.decision != "allow" else "allowed")] += 1
        recent.append({"txn_id": d.txn_id, "ts": str(payment["ts"]), "payer_id": payment["payer_id"],
                       "payee_vpa": payment["payee_vpa"], "amount": payment["amount"], "category": payment["category"],
                       "score": d.score, "decision": d.decision, "reasons": d.reasons,
                       "actual": None if label is None else ("fraud" if label else "legit"),
                       "fraud_type": fraud_type or None})

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": scorer.version, "users_known": len(scorer.engine.payers),
                "uptime_s": round(time.time() - started)}

    @app.get("/model")
    def model():
        c = scorer.card
        return {"version": c["version"], "trained_at": c["trained_at"], "thresholds": c["thresholds"],
                "test_metrics": c["test_metrics"], "scenario_recall": c["scenario_recall"], "n_features": len(c["features"])}

    @app.post("/score", response_model=DecisionOut, dependencies=[Depends(check_key)])
    def score(payment: Payment, explain: Literal["flagged", "always", "never"] = "flagged"):
        p = payment.model_dump()
        p["txn_id"] = p["txn_id"] or f"api-{uuid.uuid4().hex[:12]}"
        p["ts"] = p["ts"] or datetime.now()
        d = scorer.score(p, explain=explain)
        record(p, d)
        return DecisionOut(**{k: getattr(d, k) for k in DecisionOut.model_fields})

    @app.post("/demo/replay", dependencies=[Depends(check_key)])
    def demo_replay(body: ReplayIn):
        """Score the next N payments from the held-out future, as if they were arriving live."""
        if not replay:
            raise HTTPException(409, "Replay finished: all future payments have been scored.")
        out = Counter()
        for _ in range(min(body.count, len(replay))):
            row = replay.popleft()
            payment = {k: row[k] for k in PAYMENT_FIELDS}
            d = scorer.score(payment)
            record(payment, d, int(row["is_fraud"]), row.get("fraud_type", ""))
            out[d.decision] += 1
        return {"scored": sum(out.values()), "decisions": dict(out), "remaining": len(replay)}

    @app.get("/stats")
    def stats():
        lat = np.array(latencies) if latencies else np.zeros(1)
        tp, fn = truth[("fraud", "flagged")], truth[("fraud", "allowed")]
        fp = truth[("legit", "flagged")]
        return {
            "decisions": {k: counts[k] for k in ("allow", "review", "block")},
            "total": sum(counts.values()),
            "latency_ms": {f"p{q}": round(float(np.percentile(lat, q)), 3) for q in (50, 95, 99)},
            "replay_accuracy": None if not truth else {
                "fraud_caught": tp, "fraud_missed": fn, "false_alarms": fp,
                "recall": round(tp / (tp + fn), 4) if tp + fn else None,
                "precision": round(tp / (tp + fp), 4) if tp + fp else None},
        }

    @app.get("/decisions")
    def decisions(limit: int = Query(50, ge=1, le=500), only_flagged: bool = False):
        rows = [r for r in reversed(recent) if not only_flagged or r["decision"] != "allow"]
        return rows[:limit]

    app.state.scorer = scorer
    return app
