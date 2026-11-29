# FraudShield: Real-Time UPI Fraud Detection

**🔗 Live demo: [fraudshield-rjr9.onrender.com](https://fraudshield-rjr9.onrender.com)** (free hosting: the first visit may take ~1 minute to wake up, and the demo restarts from the beginning after it sleeps)

Scores every UPI payment for fraud in milliseconds and decides **allow / review / block**, with a reason for every decision ("new device + 6× usual amount + 2 am"). It monitors itself, notices when fraudsters change tactics, retrains, tests the new model in shadow, and promotes it only if it saves money.

> On the unseen test period, **XGBoost catches 97.2% of fraud while flagging only 0.1% of legitimate payments** (rules baseline: 34.2%). The scoring API decides in **~1 ms server-side (6.4 ms p99 over HTTP)** with reasons. In a 100-day production simulation, monitoring ignored a harmless Diwali shift, caught a change in fraud tactics, and promoted a retrained model that **cut weekly fraud-plus-review cost by 24%**. Analysts review alerts in a live dashboard, and their verdicts become training labels. 55 tests; CI builds and smoke-tests the Docker image.

![FraudShield dashboard: live statistics, review queue with reasons, live feed](docs/screenshots/dashboard.jpg)

```
Transaction simulator ──► Scoring API (FastAPI) ──► allow / review / block + reasons   [Phase 3 ✅]
  (UPI traffic +            │  online features: payments in last 10 min, amount vs usual, new device…
   injected fraud)          ▼
  [Phase 1 ✅]       XGBoost model ◄── registry (champion / challenger) ◄── training    [Phase 2 ✅]
                            │                                    ▲
                    Weekly monitoring: drift (PSI) + delayed-label performance          [Phase 4 ✅]
                      ──► retrain ──► shadow week ──► promote if cheaper
                            │                                    │
                    Dashboard: live feed, alerts with reasons, analyst review queue ─────┘ labels  [Phase 5 ✅]
```

**Quick start with Docker:**
```powershell
docker build -t fraudshield .
docker run -p 8000:8000 fraudshield          # dashboard at http://localhost:8000, API docs at /docs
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

# Phase 4: 100 days with a Diwali week and a change in fraud tactics, then the monitoring simulation
.\.venv\Scripts\python.exe -m fraudshield.simulator --days 100 --festival-day 51 --drift-day 64 --out data_drift
.\.venv\Scripts\python.exe -m fraudshield.monitor --data data_drift  # docs/monitoring_report.md
```

The datasets are generated, not downloaded: the same `--seed` always produces the same data, so `data/` is not committed.

## Phase 1: the data

Real bank transactions are private, so this project **simulates** them. That's standard for fraud portfolio projects. The README says so openly, and the simulator is designed so the ML problem is realistic, not easy.

**542,370 transactions · 5,000 users · 60 days · 2,713 fraudulent (0.50%) in 854 incidents** ([full report](docs/data_report.md))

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
| new payee in last 24 h | 0.917 |
| payments in last 10 min | 0.796 |
| new device in last 24 h | 0.765 |
| amount vs user's usual | 0.730 |
| away from home city | 0.682 |
| night (0–5 am) | 0.603 |

No single clue is enough. "New payee" scores 0.92, but 16% of *normal* payments also go to someone new. Alone, it would flag ~76,000 innocent payments to catch 2,700 frauds. The model must **combine** clues, which is Phase 2.

### Design decisions
1. **Fraud is learnable but not trivial.** Every fraud signal also occurs in normal behaviour. A test fails if any single clue reaches AUC 0.95.
2. **No fraud in the first week,** so every victim has a history to compare against, as in a real bank.
3. **Labels and ground truth are separate from features.** `is_fraud`, `fraud_type`, `incident_id` and `truth.json` (mule accounts, fake shops) are for training and evaluation only.
4. **Point-in-time clues.** Every clue uses only *earlier* transactions. Using future data ("leakage") is the most common mistake in fraud projects, and interviewers check for it.
5. **Reproducible:** one seed, one dataset. Settings live in [config.py](fraudshield/config.py), including the tactics change and festival week used in Phase 4.

### Interview questions for Phase 1
1. Why is accuracy a useless metric at 0.5% fraud? What would you use instead?
2. Why did you deliberately add legitimate behaviour that looks like fraud?
3. What is data leakage, and how could it sneak into fraud features?
4. Social engineering happens on the victim's own phone. How could a model still catch it?
5. Why is "single-signal AUC" a useful sanity check on a synthetic dataset?

## Phase 2: features and models

### One feature engine for training and live scoring
[features.py](fraudshield/features.py) is a **streaming** engine: for each payment it computes 37 features from the state *before* the payment, then updates the state. Training replays history through it, and the Phase 3 API calls the exact same code, so there's **no training/serving skew** and **no leakage by construction**. Two tests prove both: features of earlier payments never change when later ones are added, and the batch and live paths give identical numbers. It runs at about 5,800 payments per second (about 0.2 ms each).

| Family | Examples |
|---|---|
| **Payer:** is this normal for *this* user? | amount vs their usual and their largest, new device and device age (capped at 7 days), first payment to this payee, payments in last 10 min / 1 h, tiny "test" payments, away from usual city |
| **Payee:** who receives the money? | people paying this payee in 24 h / 7 days, share of first-time payers, account age, merchant registration age |
| **Context** | hour, night, weekend, category |

### Time-based split
Days 1–7 are warm-up (history only) · **train** days 8–41 · **validation** days 42–50 (early stopping and thresholds) · **test** days 51–60, used once. A random split would let the model learn from the future (for example, a mule account first seen next month).

### Results on the unseen test period ([full report](docs/model_report.md))

| Model | PR-AUC | Recall @ 0.1% false alarms | Recall @ 0.5% false alarms |
|---|---|---|---|
| Rules (what a bank might run before ML) | 0.530 | 34.2% | 63.7% |
| Logistic regression | 0.914 | 82.0% | 95.4% |
| Random forest | 0.979 | 96.3% | 98.8% |
| **XGBoost** | **0.988** | **97.2%** | **99.5%** |

![Precision-recall curves on the test period](docs/img/pr_curves.png)

**At the chosen operating point** (thresholds picked on validation by business cost: missed-fraud ₹ + ₹75 per alert), XGBoost on the 10 test days flags **98.9% of fraudulent payments** and stops **99.6% of fraudulent rupees**, with **83 alerts a day, 27 of them false**, out of ~8,700 payments a day. A second, stricter threshold **auto-blocks** 96.1% of fraud at 91.0% precision; the rest goes to an analyst.

| Scenario | Caught |
|---|---|
| Account takeover | 100% |
| Social engineering | 100% |
| Test then drain | 100% |
| **Fake merchant** | **84.6%**: the hard case (a hijacked old shop selling at normal prices) |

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
| 1 | 329 req/s | 2.8 ms | 6.4 ms |
| 4 | **518 req/s** | 7.0 ms | 17.5 ms |
| 16 | 543 req/s | 28.7 ms | 40.8 ms |

Scoring itself takes **~1 ms**; the rest is HTTP and JSON. Throughput levels off at about 540 req/s because the per-user state is shared, so a worker scores one payment at a time. To scale out, run several workers and route each payer to the same one (shard by payer ID), or move the state to Redis. That's the production design; this repo keeps the state in memory.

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

## Phase 4: monitoring, retraining and champion vs challenger

A 100-day simulation of the model in production ([full report](docs/monitoring_report.md)):
- **Days 51–57, Diwali (harmless):** 40% more payments and much more shopping. The *data* shifts, but fraud doesn't.
- **From day 64, fraudsters adapt (harmful):** they've learned new devices get blocked, so takeovers move to **remote-access apps on the victim's own phone** (attacker-phone takeovers fall from 69% to 17%), amounts get smaller, and they switch to fresh mule accounts.

Every week, [monitor.py](fraudshield/monitor.py) does what an ML team would, using only what it would know that day:

| Check | Needs labels? | Used for |
|---|---|---|
| **Data drift:** PSI of features and scores, this week vs the previous 4 weeks ([drift.py](fraudshield/drift.py)) | No, so it's available at once | Early warning: "investigate". It never triggers retraining by itself |
| **Performance:** recall and PR-AUC on the latest week whose fraud labels have arrived (**3-day delay**) | Yes | A drop of more than 10 points schedules a retrain |
| **Retrain:** one week after the alert, so the new pattern has labelled examples; the last 2 weeks weighted 3× | Yes | Produces a **challenger** |
| **Shadow week:** the challenger scores every payment but decides nothing | No | Fair side-by-side comparison on identical traffic |
| **Promote** if the challenger's **business cost** (missed-fraud ₹ + ₹75 per alert) is ≥5% lower and its PR-AUC is no worse ([registry.py](fraudshield/registry.py) logs why) | Yes | The same yardstick used to choose thresholds in Phase 2 |

### What happened
| Check day | What the monitor saw | Action |
|---|---|---|
| 57 | Score PSI **0.32 (major)**, Diwali; recall 99% | Investigate, **don't retrain**: performance is fine ✅ |
| 71 | Recall on labelled days 61–67 fell to **87%** (expected 99%); moderate drift | Performance alert → retrain next week |
| 78 | Challenger `v2` trained on days 8–70 (recent days weighted) | Shadow from day 78 |
| 92 | Shadow week 78–84: **cost ₹55,973 vs ₹73,198 (−24%)**, missed fraud **₹20,348 vs ₹43,348**, recall 99% vs 95%, PR-AUC 0.987 vs 0.980, at 18 vs 9 false alarms a day | **Promoted** ✅ |

![Weekly recall: never retrain vs the monitored system](docs/img/monitoring_timeline.png)

With full hindsight, the old model **dipped from 99% to 85% recall** in the first week of new tactics. Social engineering fell from 93% to 77% and fake shops from 92% to 78%. It then **partly recovered on its own** (93% → 98%), because its payee-network features adapt: once new mule accounts have received from several victims, they look suspicious again. The promoted model reached **100% recall and PR-AUC 0.996** in its first live week (old model: 98%, 0.989).

### Honest notes (say these in interviews)
- **The monitor found three bugs in my own features.** `payer_age_days` and device age "drifted" every week (PSI 8.3 and 2.7), because in a simulation where everyone joins on day 1 they just measure time since the start, so production values always exceeded the training range. I removed the first, capped the second at 7 days, excluded calendar-growing features from drift checks, and switched drift to a **rolling 4-week reference** so slow maturing doesn't look like drift.
- **My first retraining policy was wrong.** The challenger trained right after the alert had *no* new-tactic fraud in its training data (it only reached validation), so it lost. Waiting a week for labels and weighting recent data fixed that.
- **I changed the promotion rule twice, after seeing results.** That's a real risk of fooling yourself, so here's the history: "+0.02 PR-AUC" was impossible near a 0.98 ceiling, and an ad-hoc false-alarm cap was arbitrary. The final rule reuses Phase 2's business-cost formula rather than a new number picked to get a result.
- **Detection to fix took 28 days** (tactics changed on day 64; the better model went live on day 92). Most of that is waiting for labels and the shadow week. Faster fraud reports, or a shorter shadow when the gap is large, would cut it. A good discussion point.
- **Data drift ≠ worse model.** The biggest drift alarm (Diwali) needed no action, and the harmful change produced only moderate drift. That's why the decision to retrain rests on delayed labels, not on PSI.

### Interview questions for Phase 4
1. Why didn't the Diwali drift alarm trigger retraining? What would have happened if it had?
2. Fraud labels arrive late. How does that shape the monitoring design?
3. What is a shadow deployment, and why not just compare the models on old test data?
4. Why promote on business cost instead of PR-AUC? What's the risk of changing the rule after seeing results?
5. The old model partly recovered without retraining. Why? Would you have retrained anyway?

## Phase 5: analyst dashboard, Docker and deployment

| Part | Where | Notes |
|---|---|---|
| **Live traffic** | [api.py](fraudshield/api.py) `/demo/stream` | A background thread replays held-out payments (3/s by default; start, pause and speed controls on the dashboard). The true labels are known, so **live recall and precision** are real |
| **Review queue** | `/queue`, `/queue/{txn_id}` | Review and blocked payments with their reasons. An analyst clicks **Confirm fraud** or **Legitimate** |
| **Labels for retraining** | [feedback.py](fraudshield/feedback.py) | Each verdict is stored in SQLite and exported as CSV for the next training run. This is the label source that Phase 4's "label delay" models. In the replay demo, the dashboard also shows how often analysts agreed with the ground truth |
| **Dashboard** | [static/](fraudshield/static/) | Plain HTML/CSS/JS, no build step: live stats, review queue, live feed, alerts per minute, model card and registry history. All server text is escaped before rendering; the queue doesn't redraw under the analyst's cursor |
| **Docker** | [Dockerfile](Dockerfile) | Serving-only dependencies (CPU XGBoost, no MLflow or scikit-learn), demo data generated at **build** time from a fixed seed so the container starts in seconds, non-root user, health check |
| **CI** | [ci.yml](.github/workflows/ci.yml) | Tests + full pipeline, then builds the image and exercises it: health, dashboard, `/score`, a 2,000-payment replay, live stats, the review queue, non-root user |
| **Deploy** | [render.yaml](render.yaml) | Render blueprint (free web service from the Dockerfile) |

**Known difference in the live demo:** to fit the free server's 512 MB of memory, the deployed container simulates a **2,000-user** world, while the model was trained on 5,000 users. In a smaller world, shops have fewer customers, so payee-popularity features run lower and ordinary payees look slightly more suspicious: expect a somewhat higher false-alarm rate online than in the offline report. It's a small, real example of the distribution shift Phase 4 monitors for. The fix would be to train on the same world size, or to normalise those features by population.

**Fixed while testing in the browser:** explanations said "large amount: ₹6" for a tiny card-testing payment (SHAP says a feature pushed the score *up*, not in which direction the value is unusual), and raw names like "cat electronics" leaked through. Reason texts are now direction-aware and tested.

### Interview questions for Phase 5
1. How do analyst decisions get back into the model, and why does that create a label delay?
2. Why generate the demo data at Docker build time rather than at container start?
3. Why a separate, smaller requirements file for serving?
4. What would you change before letting real analysts use this? (authentication, audit log, persistent state, multiple workers)
5. SHAP said "amount" pushed a ₹6 payment toward fraud. Why was the first explanation text wrong?

## Roadmap
- [x] **Phase 1:** transaction simulator, 4 fraud scenarios, data report, tests
- [x] **Phase 2:** streaming feature engine, time-based split, rules vs LR vs RF vs XGBoost, PR-AUC, cost-based thresholds, MLflow tracking
- [x] **Phase 3:** real-time scoring API, shared feature engine, SHAP reasons, load test
- [x] **Phase 4:** PSI drift monitoring, delayed-label performance checks, scheduled retraining, shadow testing, cost-based promotion, model registry
- [x] **Phase 5:** analyst dashboard and review queue, feedback labels, Docker image, CI container tests, Render blueprint
- [ ] Next: persist the feature state (Redis) and run several workers sharded by payer; feed exported analyst labels into the Phase 4 retraining automatically

> **Windows note:** if Smart App Control blocks a library's DLL (`An Application Control policy has blocked this file`), install `scipy==1.16.3`, which loads where newer builds are blocked. Keep the project at a short path such as `C:\projects\fraudshield`.
