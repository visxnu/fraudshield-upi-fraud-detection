# Model report

Trained 2026-11-29 15:35 · 309,863 training payments (days 8-41) · tested on 86,859 unseen payments from days 51-60 (423 fraudulent).

## Comparison on the test period

| Model | PR-AUC | ROC-AUC | Recall @ 0.1% false alarms | Recall @ 0.5% false alarms |
|---|---|---|---|---|
| Rules (no ML) | 0.508 | 0.848 | 35.0% | 64.3% |
| Logistic regression | 0.912 | 0.999 | 84.4% | 93.6% |
| Random forest | 0.984 | 1.000 | 96.2% | 99.5% |
| XGBoost | 0.988 | 1.000 | 97.9% | 99.5% |

Random guessing would score a PR-AUC of 0.005 (the fraud rate).

![Precision-recall curves](img/pr_curves.png)

## XGBoost at its operating point

Thresholds were chosen on the validation period: **review** at score ≥ 0.032 (minimises missed-fraud ₹ + ₹75 per alert) and **block** at score ≥ 0.154 (≥90% precision).

| On the test period (10 days) | Value |
|---|---|
| Fraudulent payments flagged (review or block) | 98.3% |
| **Fraudulent rupees stopped** | **99.5%** |
| Alerts that are real fraud (precision) | 77.2% |
| Alerts per day / false alarms per day | 54 / 12 (out of ~8,685 payments a day) |
| Blocked automatically: share of fraud / precision | 97.2% / 88.8% |

![Recall by fraud scenario](img/recall_by_scenario.png)

![Feature importance](img/feature_importance.png)
