# Latency report

Model `v20261129-172253` · 3,000 real HTTP requests per level to `POST /score`, single uvicorn worker on a laptop, client and server on the same machine.

| Concurrent clients | Throughput | p50 | p95 | p99 | Server-side scoring (p50) |
|---|---|---|---|---|---|
| 1 | 329 req/s | 2.8 ms | 3.8 ms | 6.4 ms | 1.01 ms |
| 4 | 518 req/s | 7.0 ms | 11.3 ms | 17.5 ms | 1.89 ms |
| 16 | 543 req/s | 28.7 ms | 33.3 ms | 40.8 ms | 15.11 ms |

Server-side scoring (features + XGBoost + explanation when flagged) is the time inside `Scorer.score`; the rest is HTTP, JSON and the client. Scoring holds a lock because the per-user state is shared, so one worker scores one payment at a time: more clients raise latency more than throughput. To scale, run several workers and route each payer to the same worker (shard by payer ID), or move the state to Redis.
