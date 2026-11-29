# Model report

Trained 2026-11-29 17:22 · 309,705 training payments (days 8-41) · tested on 87,004 unseen payments from days 51-60 (568 fraudulent).

## Comparison on the test period

| Model | PR-AUC | ROC-AUC | Recall @ 0.1% false alarms | Recall @ 0.5% false alarms |
|---|---|---|---|---|
| Rules (no ML) | 0.530 | 0.840 | 34.2% | 63.7% |
| Logistic regression | 0.914 | 0.999 | 82.0% | 95.4% |
| Random forest | 0.979 | 1.000 | 96.3% | 98.8% |
| XGBoost | 0.988 | 1.000 | 97.2% | 99.5% |

Random guessing would score a PR-AUC of 0.007 (the fraud rate).

![Precision-recall curves](img/pr_curves.png)

## XGBoost at its operating point

Thresholds were chosen on the validation period: **review** at score ≥ 0.006 (minimises missed-fraud ₹ + ₹75 per alert) and **block** at score ≥ 0.070 (≥90% precision).

| On the test period (10 days) | Value |
|---|---|
| Fraudulent payments flagged (review or block) | 98.9% |
| **Fraudulent rupees stopped** | **99.6%** |
| Alerts that are real fraud (precision) | 67.6% |
| Alerts per day / false alarms per day | 83 / 27 (out of ~8,700 payments a day) |
| Blocked automatically: share of fraud / precision | 96.1% / 91.0% |

![Recall by fraud scenario](img/recall_by_scenario.png)

![Feature importance](img/feature_importance.png)
