# Dataset report

Generated from `data` · 542,371 transactions · 5,000 users · 01 Sep 2026 – 31 Oct 2026. Statistics below cover days 8+ (479,301 transactions), so every user has a week of history.

**Fraud rate: 0.57%** (2,714 fraudulent transactions in 837 incidents). Like real payments data, it's heavily imbalanced: a model that always says "not fraud" is 99.5% *accurate* and completely useless. That's why accuracy is never used here.

## Fraud scenarios

| Scenario | Incidents | Transactions | Median ₹ | At night (0–5 am) | New device (24 h) | New payee (24 h) | Away from home city |
|---|---|---|---|---|---|---|---|
| account_takeover | 293 | 1,201 | 18,100 | 41% | 68% | 100% | 56% |
| fake_merchant | 161 | 161 | 3,999 | 3% | 1% | 99% | 0% |
| social_engineering | 253 | 478 | 4,650 | 0% | 1% | 100% | 0% |
| test_then_drain | 130 | 874 | 7 | 21% | 70% | 100% | 42% |
| *normal payments* | – | 476,587 | 562 | 3% | 0% | 16% | 0% |

Each scenario leaves a different trace, and **social engineering** (victim pays from their own phone, in their own city, in the daytime) leaves almost none of the obvious ones. It can only be caught through who receives the money and how unusual the amount is.

## Is it a fair ML problem? Single-signal AUC

How well does each clue *alone* separate fraud from normal? (0.5 = no better than a coin flip, 1.0 = perfect)

| Clue (computed from past data only) | AUC alone |
|---|---|
| new payee 24h | 0.918 |
| payments last 10min | 0.799 |
| new device 24h | 0.762 |
| amount vs usual | 0.715 |
| raw amount (₹) | 0.700 |
| away from home city | 0.689 |
| night 0 to 5am | 0.610 |

The best single clue reaches 0.92: useful, but far from perfect. Normal users also get new phones, travel, pay new people and make big purchases, so a good model has to **combine** clues. That's the job of Phase 2.

## Charts

![Share of normal and fraudulent payments by hour of day](img/hour_of_day.png)

![Distribution of payment amounts for normal and fraudulent payments](img/amounts.png)

Ground truth (`truth.json`: mule accounts, fake merchants, incidents) is for evaluation only and is never used as a model feature.
