# FraudShield: Real-Time UPI Fraud Detection

Scores every UPI payment for fraud in milliseconds and decides **allow / review / block**, with a reason for every decision ("new device + 6× usual amount + 2 am"). It monitors itself and retrains when fraudsters change tactics.

> **Status:** Phase 3 of 5 complete. On the unseen test period, **XGBoost catches 97.9% of fraud while flagging only 0.1% of legitimate payments** (rules baseline: 35.0%). The scoring API decides in **0.8 ms server-side (3.5 ms p99 over HTTP)** and explains every flagged payment. 41 tests, including leakage, train/serve-skew and SHAP-correctness checks.

```
Transaction simulator ──► Scoring API (FastAPI) ──► allow / review / block + reasons   [Phase 3]
  (UPI traffic +            │  online features: payments in last 10 min, amount vs usual, new device…
   injected fraud)          ▼
  [Phase 1 ✅]       XGBoost model ◄── MLflow registry ◄── training pipeline           [Phase 2]
                            │
                    Drift monitoring ──► retrain ──► compare ──► promote                [Phase 4]
                            │
                    Dashboard: live feed, alerts with explanations, analyst review queue [Phase 5]
```

## Run it

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m fraudshield.simulator --out data       # 5,000 users x 60 days, ~35 s
.\.venv\Scripts\python.exe -m fraudshield.report data                # docs/data_report.md + charts
.\.venv\Scripts\python.exe -m fraudshield.train --data data          # features, 4 models, model report, MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db                    # browse experiment runs at http://127.0.0.1:5000
.\.venv\Scripts\python.exe -m uvicorn fraudshield.api:create_app --factory --port 8000   # scoring API, docs at /docs
.\.venv\Scripts\python.exe -m fraudshield.loadtest --n 3000 --concurrency 1 4 16         # with the API running
```

The dataset is generated, not downloaded: the same `--seed` always produces the same data, so `data/` is not committed.

## Phase 1: the data

Real bank transactions are private, so this project **simulates** them. That's standard for fraud portfolio projects. The README says so openly, and the simulator is designed so the ML problem is realistic, not easy.

**542,371 transactions · 5,000 users · 60 days · 2,714 fraudulent (0.50%) in 837 incidents** ([full report](docs/data_report.md))

### Normal behaviour
- 5,000 users in Kerala, Bengaluru, Chennai and Hyderabad, in three income bands, each with their own spending mix, favourite shops and 3–10 regular contacts.
- Everyday payments (groceries, food, fuel, shopping, payments to people) at realistic times of day; monthly rent, electricity bills and mobile recharges.
- **Legitimate behaviour that looks suspicious,** so fraud isn't trivially separable: new phones and app reinstalls (12% of users), second devices (6%), trips to other cities (5%), paying someone new (3% of payments), big first-time transfers (contractors, used bikes), bill-splitting bursts, newly opened shops with a rush of first-time customers, rare big electronics purchases, and night owls.
- **Hard fraud:** rented mule accounts (old, normal-looking), hijacked long-registered merchant accounts, remote-access takeovers from the victim's own phone, and "low and slow" amounts.

### Four fraud scenarios
| Scenario | What happens | Trace it leaves |
|---|---|---|
| **Account takeover** (SIM swap / stolen credentials) | Attacker on their own phone, often at night, sends 2–6 big transfers to mule accounts | New device, other city, night, burst, big amounts |
| **Social engineering** | Victim is tricked into paying from their **own** phone | Almost none: only the new payee, unusual amount, and a mule receiving from many strangers |
| **Test then drain** | ₹1–10 "does this work?" payments, then large transfers | Tiny amounts in a burst, then big ones |
| **Fake merchant** | A new online "shop" collects payments from many victims for a few days, then disappears | New, recently registered merchant with a sudden wave of first-time payers |

![Share of normal and fraudulent payments by hour of day](docs/img/hour_of_day.png)
![Distribution of payment amounts, normal vs fraud](docs/img/amounts.png)

### Is it a fair ML problem?
For each simple clue, the **single-signal AUC** measures how well it separates fraud *on its own* (0.5 = coin flip, 1.0 = perfect):

| Clue (from past data only) | AUC alone |
|---|---|
| new payee in last 24 h | 0.918 |
| payments in last 10 min | 0.799 |
| new device in last 24 h | 0.762 |
| amount vs user's usual | 0.715 |
| away from home city | 0.689 |
| night (0–5 am) | 0.610 |

No single clue is enough. "New payee" scores 0.92, but 16% of *normal* payments also go to someone new. Alone, it would flag ~76,000 innocent payments to catch 2,700 frauds. The model must **combine** clues, which is Phase 2.

### Design decisions
1. **Fraud is learnable but not trivial.** Every fraud signal also occurs in normal behaviour. A test fails if any single clue reaches AUC 0.95.
2. **No fraud in the first week,** so every victim has a history to compare against, as in a real bank.
3. **Labels and ground truth are separate from features.** `is_fraud`, `fraud_type`, `incident_id` and `truth.json` (mule accounts, fake shops) are for training and evaluation only.
4. **Point-in-time clues.** Every clue uses only *earlier* transactions. Using future data ("leakage") is the most common mistake in fraud projects, and interviewers check for it.
5. **Reproducible:** one seed, one dataset. Settings live in [config.py](fraudshield/config.py), including the scenario mix that Phase 4 changes to simulate fraudsters adapting.

### Interview questions for Phase 1
1. Why is accuracy a useless metric at 0.5% fraud? What would you use instead?
2. Why did you deliberately add legitimate behaviour that looks like fraud?
3. What is data leakage, and how could it sneak into fraud features?
4. Social engineering happens on the victim's own phone. How could a model still catch it?
5. Why is "single-signal AUC" a useful sanity check on a synthetic dataset?

## Phase 2: features and models

### One feature engine for training and live scoring
[features.py](fraudshield/features.py) is a **streaming** engine: for each payment it computes 38 features from the state *before* the payment, then updates the state. Training replays history through it, and Phase 3's API will call the exact same code, so there's **no training/serving skew** and **no leakage by construction**. Two tests prove both: features of earlier payments never change when later ones are added, and the batch and live paths give identical numbers. It runs at about 5,800 payments per second (about 0.2 ms each).

| Family | Examples |
|---|---|
| **Payer:** is this normal for *this* user? | amount vs their usual and their largest, new device and device age, first payment to this payee, payments in last 10 min / 1 h, tiny "test" payments, away from usual city |
| **Payee:** who receives the money? | people paying this payee in 24 h / 7 days, share of first-time payers, account age, merchant registration age |
| **Context** | hour, night, weekend, category |

### Time-based split
Days 1–7 are warm-up (history only) · **train** days 8–41 · **validation** days 42–50 (early stopping and thresholds) · **test** days 51–60, used once. A random split would let the model learn from the future (for example, a mule account first seen next month).

### Results on the unseen test period ([full report](docs/model_report.md))

| Model | PR-AUC | Recall @ 0.1% false alarms | Recall @ 0.5% false alarms |
|---|---|---|---|
| Rules (what a bank might run before ML) | 0.508 | 35.0% | 64.3% |
| Logistic regression | 0.912 | 84.4% | 93.6% |
| Random forest | 0.984 | 96.2% | 99.5% |
| **XGBoost** | **0.988** | **97.9%** | **99.5%** |

![Precision-recall curves on the test period](docs/img/pr_curves.png)

**At the chosen operating point** (thresholds picked on validation by business cost: missed-fraud ₹ + ₹75 per alert), XGBoost on the 10 test days flags **98.3% of fraudulent payments** and stops **99.5% of fraudulent rupees**, with **54 alerts a day, 12 of them false**, out of ~8,700 payments a day. A second, stricter threshold **auto-blocks** 97.2% of fraud at 88.8% precision; the rest goes to an analyst.

| Scenario | Caught |
|---|---|
| Account takeover | 100% |
| Test then drain | 100% |
| Social engineering | 95.6% |
| **Fake merchant** | **63.6%**: the hard case (a hijacked old shop selling at normal prices) |

### Honest notes (say these in interviews)
- **The first model scored PR-AUC 0.994. I didn't report it; I investigated.** There was no leakage, but the simulator was too easy: fraud was always huge, mules and fake shops were always brand new, and only 2% of normal users ever changed device, so "device age" alone carried 40% of the model. I added realistic hard cases (rented mule accounts, hijacked merchants, remote-access takeovers, small frauds, legitimate look-alikes, app reinstalls and second devices) and then **stopped tuning the data**, rather than tuning it toward a target score.
- **Synthetic data overstates real-world performance.** Real fraud has label noise (unreported fraud, disputed payments) and adversaries who adapt. The *relative* results are the meaningful ones: ML vs rules, which scenarios are hard, and the cost trade-off. Phase 4 tests what happens when fraudsters change tactics.
- **Device signals dominate,** as they do in real UPI fraud systems, which is exactly why remote-access scams (on the victim's own phone) are so damaging in practice.

### Interview questions for Phase 2
1. Why replay history through a streaming engine instead of computing features with pandas group-bys?
2. Why a time-based split? What could go wrong with a random split here?
3. Why PR-AUC and recall at a fixed false-alarm rate, instead of accuracy or ROC-AUC?
4. How did you choose the thresholds? Why two (review and block)?
5. Your first model scored 0.994. How did you know something was wrong, and what did you do?

## Phase 3: real-time scoring API

```
POST /score  {"payer_id": "U00042", "payee_vpa": "quick.cash777@ybl", "payee_kind": "person", "category": "p2p",
              "amount": 45000, "device_id": "NEW-PHONE-1", "city": "Delhi", "app": "Paytm", "ts": "2026-10-21T02:14:00"}

→ {"score": 0.882, "decision": "block", "latency_ms": 4.8,
   "reasons": ["payment from a device never seen for this user",
               "amount ₹45,000 is 92× this user's usual",
               "first payment to this payee"]}
```
The same user's normal ₹480 grocery payment scores 0.00001 → **allow**.

| Part | Where | Notes |
|---|---|---|
| **Scorer** | [scoring.py](fraudshield/scoring.py) | Same `FeatureEngine` as training → XGBoost → allow / review / block using the model card's thresholds → state update. Every *attempt* updates the state, even blocked ones, because a burst of blocked attempts is itself a signal |
| **Explanations** | scoring.py | XGBoost's built-in **TreeSHAP** (`pred_contribs`), exact for tree models with no extra library. The top positive contributions become plain sentences. Computed only for review/block by default, since those are the payments someone will ask "why?" about |
| **Online state** | `warm_engine` | At startup, replays history (days 1–50: 450k payments in **8 s**) so every user's past is known; then it learns from each live payment |
| **API** | [api.py](fraudshield/api.py) | FastAPI: `/score` (validated input, e.g. the ₹1,00,000 UPI limit; optional `X-API-Key`), `/model`, `/stats` (decision counts, p50/p95/p99), `/decisions` (recent, for the dashboard), `/demo/replay` (score held-out payments as live traffic, with live precision and recall) |
| **Load test** | [loadtest.py](fraudshield/loadtest.py) | Real HTTP requests with held-out payments in time order ([report](docs/latency_report.md)) |

### Performance (laptop, one worker)
| Concurrent clients | Throughput | p50 | p99 |
|---|---|---|---|
| 1 | 409 req/s | 2.3 ms | 3.5 ms |
| 4 | **629 req/s** | 6.0 ms | 10.0 ms |
| 16 | 626 req/s | 24.9 ms | 36.2 ms |

Scoring itself takes **0.8 ms**; the rest is HTTP and JSON. Throughput levels off at about 630 req/s because the per-user state is shared, so a worker scores one payment at a time. To scale out, run several workers and route each payer to the same one (shard by payer ID), or move the state to Redis. That's the production design; this repo keeps the state in memory.

### Verified by tests
- **Live = offline:** the API's score for a payment equals the training pipeline's score (to 0.0001).
- **SHAP is exact:** bias + contributions = the model's raw output for every payment checked.
- The model refuses to load if its feature list differs from the code's, so a stale model can never silently get the wrong inputs.

### Interview questions for Phase 3
1. How do you guarantee the features at scoring time match the features at training time?
2. What does a SHAP value mean for one payment? Why compute it only for flagged payments?
3. Why does throughput stop growing beyond 4 clients? How would you scale to 10,000 payments a second?
4. Should a *blocked* payment update the user's state? Why?
5. What happens to this service's state on restart, and how would you make it durable?

## Roadmap
- [x] **Phase 1:** transaction simulator, 4 fraud scenarios, data report, tests
- [x] **Phase 2:** streaming feature engine, time-based split, rules vs LR vs RF vs XGBoost, PR-AUC, cost-based thresholds, MLflow tracking
- [x] **Phase 3:** real-time scoring API, shared feature engine, SHAP reasons, load test (p99 3.5 ms)
- [ ] **Phase 4:** drift detection, automatic retraining, champion vs challenger
- [ ] **Phase 5:** dashboard with analyst review queue, Docker, CI, deploy

> **Windows note:** if Smart App Control blocks a library's DLL (`An Application Control policy has blocked this file`), install `scipy==1.16.3`, which loads where newer builds are blocked. Keep the project at a short path such as `C:\projects\fraudshield`.
