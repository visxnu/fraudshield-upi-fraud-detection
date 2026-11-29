# Latency report

Model `v20261129-1535` · 3,000 real HTTP requests per level to `POST /score`, single uvicorn worker on a laptop, client and server on the same machine.

| Concurrent clients | Throughput | p50 | p95 | p99 | Server-side scoring (p50) |
|---|---|---|---|---|---|
| 1 | 409 req/s | 2.3 ms | 2.6 ms | 3.5 ms | 0.81 ms |
| 4 | 629 req/s | 6.0 ms | 7.8 ms | 10.0 ms | 1.66 ms |
| 16 | 626 req/s | 24.9 ms | 27.9 ms | 36.2 ms | 15.09 ms |

Server-side scoring (features + XGBoost + explanation when flagged) is the time inside `Scorer.score`; the rest is HTTP, JSON and the client. Scoring holds a lock because the per-user state is shared, so one worker scores one payment at a time: more clients raise latency more than throughput. To scale, run several workers and route each payer to the same worker (shard by payer ID), or move the state to Redis.
