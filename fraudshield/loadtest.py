"""Load-test a running scoring API with real HTTP requests.

    # terminal 1
    .\\.venv\\Scripts\\python.exe -m uvicorn fraudshield.api:create_app --factory --port 8000
    # terminal 2
    .\\.venv\\Scripts\\python.exe -m fraudshield.loadtest --n 5000 --concurrency 1 4 16

Sends held-out payments (after the API's warm-up cutoff, in time order) to POST /score and
measures what a CLIENT experiences: end-to-end latency (network + JSON + features + model)
and throughput. Writes docs/latency_report.md.
"""
import argparse
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from .simulator import load_transactions

DOCS = Path(__file__).resolve().parent.parent / "docs"
FIELDS = ["txn_id", "ts", "payer_id", "payee_vpa", "payee_kind", "category", "amount", "device_id", "city", "app"]


def payments(data_dir: Path, from_day: int, n: int) -> list[dict]:
    tx = load_transactions(data_dir)
    cutoff = tx["ts"].min().normalize() + pd.Timedelta(days=from_day)
    rows = tx[tx["ts"] >= cutoff].head(n)[FIELDS].copy()
    rows["ts"] = rows["ts"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    rows["amount"] = rows["amount"].astype(int)
    return rows.to_dict("records")


def run_level(url: str, batch: list[dict], concurrency: int) -> dict:
    lat: list[float] = []
    server: list[float] = []
    lock = threading.Lock()
    clients = threading.local()

    def send(p):
        if not hasattr(clients, "c"):
            clients.c = httpx.Client(base_url=url, timeout=10)
        t0 = time.perf_counter()
        r = clients.c.post("/score", json=p)
        ms = (time.perf_counter() - t0) * 1000
        r.raise_for_status()
        with lock:
            lat.append(ms)
            server.append(r.json()["latency_ms"])

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(send, batch))
    wall = time.perf_counter() - t0
    a = np.array(lat)
    return {"concurrency": concurrency, "n": len(a), "throughput": len(a) / wall,
            "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
            "server_p50": statistics.median(server)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--data", default="data")
    ap.add_argument("--from-day", type=int, default=50, help="must match the API's WARM_UNTIL_DAY")
    ap.add_argument("--n", type=int, default=3000, help="payments per concurrency level")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    a = ap.parse_args()

    levels = a.concurrency
    all_payments = payments(Path(a.data), a.from_day, a.n * len(levels) + 200)
    warm, rest = all_payments[:200], all_payments[200:]
    with httpx.Client(base_url=a.url, timeout=10) as c:
        info = c.get("/health").json()
        for p in warm:                                   # JIT / connection warm-up, not measured
            c.post("/score", json=p).raise_for_status()

    results = []
    for i, conc in enumerate(levels):                    # each level gets the NEXT slice, so time keeps moving forward
        r = run_level(a.url, rest[i * a.n:(i + 1) * a.n], conc)
        results.append(r)
        print(f"concurrency {conc:>3}: {r['throughput']:,.0f} req/s · p50 {r['p50']:.1f} ms · "
              f"p95 {r['p95']:.1f} ms · p99 {r['p99']:.1f} ms (server-side p50 {r['server_p50']:.2f} ms)")

    lines = [
        "# Latency report",
        "",
        f"Model `{info['model_version']}` · {a.n:,} real HTTP requests per level to `POST /score`, single "
        "uvicorn worker on a laptop, client and server on the same machine.",
        "",
        "| Concurrent clients | Throughput | p50 | p95 | p99 | Server-side scoring (p50) |",
        "|---|---|---|---|---|---|",
    ]
    lines += [f"| {r['concurrency']} | {r['throughput']:,.0f} req/s | {r['p50']:.1f} ms | {r['p95']:.1f} ms | "
              f"{r['p99']:.1f} ms | {r['server_p50']:.2f} ms |" for r in results]
    lines += [
        "",
        "Server-side scoring (features + XGBoost + explanation when flagged) is the time inside `Scorer.score`; "
        "the rest is HTTP, JSON and the client. Scoring holds a lock because the per-user state is shared, so one "
        "worker scores one payment at a time: more clients raise latency more than throughput. To scale, run "
        "several workers and route each payer to the same worker (shard by payer ID), or move the state to Redis.",
    ]
    DOCS.mkdir(exist_ok=True)
    (DOCS / "latency_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote docs/latency_report.md")


if __name__ == "__main__":
    main()
