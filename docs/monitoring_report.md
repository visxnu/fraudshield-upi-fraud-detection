# Monitoring report: drift, retraining, champion vs challenger

A 100-day simulation with a harmless change (Diwali shopping, days 51-57) and a harmful one (fraudsters switch tactics from day 64). Fraud labels arrive 3 days late. Each weekly check uses only what the team would know that day.

## Weekly checks

| Check day | Traffic days | Score PSI | Biggest feature shift (PSI) | Labelled days | Recall | PR-AUC | Action |
|---|---|---|---|---|---|---|---|
| 57 ⚠️data | 50-56 | 0.32 (major) | money received by payee in 24 h: 0.64 | 47-53 | 99% | 0.987 | investigate data drift (no retrain: performance is fine) |
| 64 | 57-63 | 0.05 (stable) | amount vs this user's largest payment: 0.21 | 54-60 | 98% | 0.985 | none |
| 71 ⚠️data ⚠️performance | 64-70 | 0.13 (moderate) | money received by payee in 24 h: 0.74 | 61-67 | 87% | 0.934 | performance alert: collect a week of fresh labels, retrain on day 78 |
| 78 ⚠️data | 71-77 | 0.14 (moderate) | money received by payee in 24 h: 0.71 | 68-74 | 92% | 0.967 | retrained v2-day78 → shadow from day 78 |
| 85 ⚠️data | 78-84 | 0.12 (moderate) | money received by payee in 24 h: 0.73 | 75-81 | 95% | 0.971 | investigate data drift (no retrain: performance is fine) |
| 92 | 85-91 | 0.00 (stable) | share of payee's payers who are first-timers: 0.16 | 82-88 | 96% | 0.978 | PROMOTED v2-day78 (shadow week days 78-84: cost ₹55,973 vs ₹73,198 (missed fraud ₹20,348 vs ₹43,348), recall 99% vs 95%, PR-AUC 0.987 vs 0.980, false alarms/day 18 vs 9) |
| 99 | 92-98 | 0.00 (stable) | cat_utilities: 0.10 | 89-95 | 100% | 0.995 | none |

![Weekly recall: never retrain vs monitored system](img/monitoring_timeline.png)

## With full hindsight: never retrain vs the monitored system

| Week (days) | Frauds | Recall: never retrain | Recall: monitored | PR-AUC: never retrain | PR-AUC: monitored |
|---|---|---|---|---|---|
| 50-56 | 335 | 99% | 99% | 0.977 | 0.977 |
| 57-63 | 337 | 97% | 97% | 0.983 | 0.983 |
| 64-70 | 344 | 85% | 85% | 0.928 | 0.928 |
| 71-77 | 284 | 93% | 93% | 0.964 | 0.964 |
| 78-84 | 354 | 95% | 95% | 0.980 | 0.980 |
| 85-91 | 363 | 97% | 97% | 0.984 | 0.984 |
| 92-98 | 325 | 98% | 100% | 0.989 | 0.996 |

## Which fraud got through? (share flagged by v1)

| Scenario | Before new tactics (days 50-63) | First week of new tactics (64-70) | Later (71-99) |
|---|---|---|---|
| account_takeover | 100% | 86% | 96% |
| fake_merchant | 92% | 78% | 88% |
| social_engineering | 93% | 77% | 96% |
| test_then_drain | 100% | 100% | 100% |

## Registry events

| When | Event | Version | Reason |
|---|---|---|---|
| day 50 | registered | v1-day50 | initial model, trained on days 8-41 |
| day 50 | promoted | v1-day50 | initial deployment |
| day 78 | registered | v2-day78 | scheduled retrain after the day-71 performance alert; trained on days 8-70 (last 14 days weighted 3x) |
| day 92 | retired | v1-day50 | replaced by v2-day78 |
| day 92 | promoted | v2-day78 | shadow week days 78-84: cost ₹55,973 vs ₹73,198 (missed fraud ₹20,348 vs ₹43,348), recall 99% vs 95%, PR-AUC 0.987 vs 0.980, false alarms/day 18 vs 9 |
