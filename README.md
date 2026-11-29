# FraudShield: Real-Time UPI Fraud Detection

Scores every UPI payment for fraud in milliseconds and decides **allow / review / block**, with a reason for every decision ("new device + 6× usual amount + 2 am"). It monitors itself and retrains when fraudsters change tactics.

> **Status:** Phase 1 of 5 complete: a realistic transaction simulator with four fraud scenarios (11 tests).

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
```

The dataset is generated, not downloaded: the same `--seed` always produces the same data, so `data/` is not committed.

## Phase 1: the data

Real bank transactions are private, so this project **simulates** them. That's standard for fraud portfolio projects. The README says so openly, and the simulator is designed so the ML problem is realistic, not easy.

**510,660 transactions · 5,000 users · 60 days · 2,553 fraudulent (0.50%) in 809 incidents** ([full report](docs/data_report.md))

### Normal behaviour
- 5,000 users in Kerala, Bengaluru, Chennai and Hyderabad, in three income bands, each with their own spending mix, favourite shops and 3–10 regular contacts.
- Everyday payments (groceries, food, fuel, shopping, payments to people) at realistic times of day; monthly rent, electricity bills and mobile recharges.
- **Legitimate behaviour that looks suspicious,** so fraud isn't trivially separable: new phones (2% of users), trips to other cities (5%), paying someone new (3% of payments), rare big electronics purchases at a never-used shop, and night owls.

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
| new payee in last 24 h | 0.920 |
| new device in last 24 h | 0.828 |
| payments in last 10 min | 0.803 |
| amount vs user's usual | 0.773 |
| away from home city | 0.741 |
| night (0–5 am) | 0.677 |

No single clue is enough. "New payee" scores 0.92, but 16% of *normal* payments also go to someone new. Alone, it would flag ~72,000 innocent payments to catch 2,500 frauds. The model must **combine** clues, which is Phase 2.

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

## Roadmap
- [x] **Phase 1:** transaction simulator, 4 fraud scenarios, data report, tests
- [ ] **Phase 2:** point-in-time features, time-based split, baselines vs XGBoost, PR-AUC, cost-based threshold, MLflow
- [ ] **Phase 3:** real-time scoring API, online feature store, SHAP reasons, latency testing
- [ ] **Phase 4:** drift detection, automatic retraining, champion vs challenger
- [ ] **Phase 5:** dashboard with analyst review queue, Docker, CI, deploy

> **Windows note:** if Smart App Control blocks a library's DLL (`An Application Control policy has blocked this file`), install `scipy==1.16.3`, which loads where newer builds are blocked. Keep the project at a short path such as `C:\projects\fraudshield`.
