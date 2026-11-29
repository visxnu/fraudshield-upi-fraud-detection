"""Real-time fraud scoring API + analyst dashboard.

    .\\.venv\\Scripts\\python.exe -m uvicorn fraudshield.api:create_app --factory --port 8000
    open http://127.0.0.1:8000          (dashboard)
         http://127.0.0.1:8000/docs     (API docs)

    POST /score                 {payment} -> {score, decision, reasons, latency_ms, model_version}
    GET  /model                 model card: version, thresholds, test metrics
    GET  /registry              model versions and promotion history
    GET  /stats                 decisions, latency p50/p95/p99, live accuracy (replay), analyst stats
    GET  /decisions             recent decisions
    GET  /queue                 payments waiting for an analyst (decision = review)
    POST /queue/{txn_id}        analyst verdict {"label": "fraud"|"legit"} -> stored as a training label
    POST /demo/replay           score the next N held-out payments
    GET|POST /demo/stream       live traffic: replay held-out payments continuously (start/stop/speed)

Settings (environment variables):
    DATA_DIR=data          history to warm up from (the simulator's output)
    WARM_UNTIL_DAY=50      replay days 1..50 at startup; later days are "the future" for the live demo
    API_KEY=...            if set, /score, /queue and /demo require the header X-API-Key
    DEMO_STREAM=1          start the live traffic stream at startup
    STREAM_PER_SECOND=3    payments per second in the stream
    FEEDBACK_DB=data/feedback.db
"""
import hmac
import json
import os
import threading
import time
import uuid
from collections import Counter, OrderedDict
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .feedback import FeedbackStore
from .features import CATEGORIES
from .scoring import MODELS, Scorer, warm_engine

PAYMENT_FIELDS = ["txn_id", "ts", "payer_id", "payee_vpa", "payee_kind", "category", "amount", "device_id", "city", "app"]
STATIC = Path(__file__).parent / "static"
RECENT_MAX = 3000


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


class Verdict(BaseModel):
    label: Literal["fraud", "legit"]
    note: str = Field(default="", max_length=500)


class StreamIn(BaseModel):
    running: bool
    per_second: float | None = Field(default=None, gt=0, le=50)


def create_app(scorer: Scorer | None = None, replay_rows: list[dict] | None = None, api_key: str | None = None,
               feedback: FeedbackStore | None = None, stream: bool | None = None,
               models_dir: Path = MODELS) -> FastAPI:
    started = time.time()
    if scorer is None:
        data_dir = Path(os.getenv("DATA_DIR", "data"))
        engine, future = warm_engine(data_dir, int(os.getenv("WARM_UNTIL_DAY", "50")))
        scorer = Scorer(models_dir, engine=engine)
        replay_rows = future[PAYMENT_FIELDS + ["is_fraud", "fraud_type"]].to_dict("records")
        feedback = feedback or FeedbackStore(os.getenv("FEEDBACK_DB", str(data_dir / "feedback.db")))
    feedback = feedback or FeedbackStore()
    api_key = api_key if api_key is not None else os.getenv("API_KEY", "")
    stream_state = {"running": (os.getenv("DEMO_STREAM", "0") == "1") if stream is None else stream,
                    "per_second": float(os.getenv("STREAM_PER_SECOND", "3"))}

    lock = threading.Lock()                     # protects everything below (the stream runs in a thread)
    replay = list(replay_rows or [])
    cursor = {"i": 0}
    recent: OrderedDict[str, dict] = OrderedDict()
    latencies: list[float] = []
    counts: Counter = Counter()
    truth: Counter = Counter()
    per_minute: Counter = Counter()             # wall-clock minute -> decisions, for the dashboard chart

    def check_key(x_api_key: str = Header(default="")) -> None:
        if api_key and not hmac.compare_digest(x_api_key, api_key):
            raise HTTPException(401, "Missing or invalid X-API-Key.")

    def record(payment: dict, d, label: int | None = None, fraud_type: str = "") -> None:
        with lock:
            counts[d.decision] += 1
            latencies.append(d.latency_ms)
            del latencies[:-5000]
            per_minute[(int(time.time() // 60), d.decision)] += 1
            if label is not None:
                truth[("fraud" if label else "legit", "flagged" if d.decision != "allow" else "allowed")] += 1
            recent[d.txn_id] = {
                "txn_id": d.txn_id, "ts": str(payment["ts"])[:19], "payer_id": payment["payer_id"],
                "payee_vpa": payment["payee_vpa"], "payee_kind": payment["payee_kind"], "amount": payment["amount"],
                "category": payment["category"], "device_id": payment["device_id"], "city": payment["city"],
                "score": d.score, "decision": d.decision, "reasons": d.reasons, "model_version": d.model_version,
                "actual": None if label is None else ("fraud" if label else "legit"), "fraud_type": fraud_type or None}
            while len(recent) > RECENT_MAX:
                recent.popitem(last=False)

    def score_next() -> dict | None:
        with lock:
            if cursor["i"] >= len(replay):
                return None
            row = replay[cursor["i"]]
            cursor["i"] += 1
        payment = {k: row[k] for k in PAYMENT_FIELDS}
        d = scorer.score(payment)
        record(payment, d, int(row["is_fraud"]), row.get("fraud_type", ""))
        return {"decision": d.decision}

    stop = threading.Event()

    def streamer():
        while not stop.is_set():
            if stream_state["running"]:
                if score_next() is None:
                    stream_state["running"] = False
            stop.wait(1 / stream_state["per_second"])

    @asynccontextmanager
    async def lifespan(_app):
        t = threading.Thread(target=streamer, daemon=True, name="demo-stream")
        t.start()
        yield
        stop.set()

    app = FastAPI(title="FraudShield scoring API", version=scorer.version, lifespan=lifespan)

    # ------------------------------------------------------------------ dashboard
    if STATIC.exists():
        app.mount("/static", StaticFiles(directory=STATIC), name="static")

        @app.get("/", include_in_schema=False)
        def dashboard():
            return FileResponse(STATIC / "index.html")

    # ------------------------------------------------------------------ scoring
    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": scorer.version, "users_known": len(scorer.engine.payers),
                "uptime_s": round(time.time() - started)}

    @app.get("/model")
    def model():
        c = scorer.card
        return {"version": c["version"], "trained_at": c["trained_at"], "thresholds": c["thresholds"],
                "test_metrics": c["test_metrics"], "scenario_recall": c.get("scenario_recall", {}),
                "n_features": len(c["features"])}

    @app.get("/registry")
    def registry_view():
        path = Path(models_dir) / "registry.json"
        return json.loads(path.read_text()) if path.exists() else {"champion": scorer.version, "models": {}, "events": []}

    @app.post("/score", response_model=DecisionOut, dependencies=[Depends(check_key)])
    def score(payment: Payment, explain: Literal["flagged", "always", "never"] = "flagged"):
        p = payment.model_dump()
        p["txn_id"] = p["txn_id"] or f"api-{uuid.uuid4().hex[:12]}"
        p["ts"] = p["ts"] or datetime.now()
        d = scorer.score(p, explain=explain)
        record(p, d)
        return DecisionOut(**{k: getattr(d, k) for k in DecisionOut.model_fields})

    # ------------------------------------------------------------------ analyst workflow
    @app.get("/queue")
    def queue(limit: int = Query(50, ge=1, le=500), include: Literal["review", "flagged"] = "review"):
        """Payments waiting for a human. 'flagged' also lists blocked ones (a customer may dispute them)."""
        done = feedback.resolved_ids()
        wanted = {"review"} if include == "review" else {"review", "block"}
        with lock:
            rows = [r for r in reversed(recent.values()) if r["decision"] in wanted and r["txn_id"] not in done]
        return rows[:limit]

    @app.post("/queue/{txn_id}", dependencies=[Depends(check_key)])
    def resolve(txn_id: str, verdict: Verdict):
        with lock:
            item = recent.get(txn_id)
        if item is None or item["decision"] == "allow":
            raise HTTPException(404, "No flagged payment with that ID in the recent window.")
        out = feedback.resolve(txn_id, verdict.label, verdict.note, item)
        out["model_said"] = item["decision"]
        out["was_actually"] = item["actual"]
        return out

    # ------------------------------------------------------------------ live demo traffic
    @app.post("/demo/replay", dependencies=[Depends(check_key)])
    def demo_replay(body: ReplayIn):
        """Score the next N payments from the held-out future, as if they were arriving live."""
        out = Counter()
        for _ in range(body.count):
            r = score_next()
            if r is None:
                break
            out[r["decision"]] += 1
        if not out:
            raise HTTPException(409, "Replay finished: all future payments have been scored.")
        return {"scored": sum(out.values()), "decisions": dict(out), "remaining": len(replay) - cursor["i"]}

    @app.get("/demo/stream")
    def stream_status():
        return {**stream_state, "remaining": len(replay) - cursor["i"]}

    @app.post("/demo/stream", dependencies=[Depends(check_key)])
    def stream_control(body: StreamIn):
        stream_state["running"] = body.running and cursor["i"] < len(replay)
        if body.per_second:
            stream_state["per_second"] = body.per_second
        return stream_status()

    # ------------------------------------------------------------------ monitoring
    @app.get("/stats")
    def stats():
        with lock:
            lat = np.array(latencies) if latencies else np.zeros(1)
            tp, fn, fp = truth[("fraud", "flagged")], truth[("fraud", "allowed")], truth[("legit", "flagged")]
            now_min = int(time.time() // 60)
            timeline = [{"minute": m, **{k: per_minute[(m, k)] for k in ("allow", "review", "block")}}
                        for m in range(now_min - 29, now_min + 1)]
            decisions = {k: counts[k] for k in ("allow", "review", "block")}
        return {
            "decisions": decisions,
            "total": sum(decisions.values()),
            "latency_ms": {f"p{q}": round(float(np.percentile(lat, q)), 3) for q in (50, 95, 99)},
            "replay_accuracy": None if not (tp + fn + fp) else {
                "fraud_caught": tp, "fraud_missed": fn, "false_alarms": fp,
                "recall": round(tp / (tp + fn), 4) if tp + fn else None,
                "precision": round(tp / (tp + fp), 4) if tp + fp else None},
            "analysts": feedback.stats(),
            "timeline": timeline,
            "model_version": scorer.version,
        }

    @app.get("/decisions")
    def decisions(limit: int = Query(50, ge=1, le=500), only_flagged: bool = False):
        with lock:
            rows = [r for r in reversed(recent.values()) if not only_flagged or r["decision"] != "allow"]
        return rows[:limit]

    app.state.scorer = scorer
    app.state.feedback = feedback
    return app
