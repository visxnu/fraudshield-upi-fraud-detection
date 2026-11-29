"""Production monitoring simulation: drift detection, retraining, shadow testing, promotion.

    python -m fraudshield.simulator --days 100 --festival-day 51 --drift-day 64 --out data_drift
    python -m fraudshield.monitor --data data_drift

The timeline (one weekly check every 7 days from day 57):
    days  8-41  train the first champion · days 42-50 validate it (thresholds)
    day  50     champion goes live
    days 51-57  Diwali week: customers shop much more (harmless: data shifts, fraud doesn't)
    day  64     fraudsters change tactics (remote-access takeovers, smaller amounts, new mules)

Every weekly check uses ONLY information a real team would have at that moment:
    * data drift (PSI) on the week just finished: no labels needed, available at once
    * performance on the latest week whose fraud labels have arrived (LABEL_DELAY days late)
Rules:
    * performance drop (recall or PR-AUC well below what validation promised) -> train a challenger
      on all labelled data so far, run it in SHADOW (it scores, decides nothing)
    * once the shadow week's labels arrive, compare champion vs challenger on that same week;
      promote only if the challenger is clearly better
    * data drift alone never triggers retraining: it's logged for investigation
"""
import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xgboost as xgb  # noqa: E402

from . import registry  # noqa: E402
from .drift import MAJOR, feature_drift, level, score_psi  # noqa: E402
from .features import DESCRIPTIONS, FEATURES  # noqa: E402
from .metrics import REVIEW_COST, Thresholds, average_precision, choose_thresholds, evaluate  # noqa: E402
from .train import XGB_PARAMS, fit_xgb, load_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LABEL_DELAY = 3          # days until fraud labels arrive (victim reports, chargebacks)
FIRST_CHECK, EVERY = 57, 7
RECALL_DROP, PR_AUC_DROP = 0.10, 0.10       # alert if this far below the validation baseline
# Promotion rule, final version: the SAME business cost used to choose thresholds in Phase 2,
#     cost = rupees of fraud missed + REVIEW_COST x alerts raised,
# measured on the shadow week. Earlier attempts, kept for honesty: "+0.02 PR-AUC" (impossible near a
# ceiling of 0.98), then an ad-hoc false-alarm cap (arbitrary). Both were replaced by this one yardstick.
MIN_COST_SAVING = 0.05                      # challenger must cut total cost by at least 5%


def should_promote(challenger: dict, champion: dict) -> bool:
    cheaper = challenger["cost"] <= champion["cost"] * (1 - MIN_COST_SAVING)
    return cheaper and challenger["pr_auc"] >= champion["pr_auc"]


@dataclass
class LiveModel:
    version: str
    booster: xgb.Booster
    th: Thresholds
    baseline: dict                          # validation metrics = what we expect in production
    scores: np.ndarray = field(default=None, repr=False)

    def predict(self, X) -> np.ndarray:
        return self.booster.inplace_predict(X, iteration_range=(0, self.booster.best_iteration + 1))


def window(day: np.ndarray, a: int, b: int) -> np.ndarray:
    return (day >= a) & (day < b)


def perf(y, s, amount, th, days) -> dict:
    m = evaluate(y, s, amount, th, days) if y.sum() else {"recall": np.nan, "precision": np.nan, "money_caught": np.nan}
    m["pr_auc"] = average_precision(y, s) if y.sum() else np.nan
    m["frauds"] = int(y.sum())
    flagged = s >= th.review
    m["missed_rupees"] = float(amount[(y == 1) & ~flagged].sum())
    m["cost"] = m["missed_rupees"] + REVIEW_COST * float(flagged.sum())
    return m


RECENT_DAYS, RECENT_WEIGHT = 14, 3.0   # retraining counts the last two weeks 3x: new tactics are rare at first
ROLLING_REFERENCE = 28                  # drift is measured against the previous 4 weeks, not the old training data


def train_model(X, y, amount, day, train_until: int, valid_days: int, name: str, recent_weight: bool = False) -> LiveModel:
    tr, va = window(day, 7, train_until - valid_days), window(day, train_until - valid_days, train_until)
    weight = None
    if recent_weight:
        weight = np.where(day[tr] >= train_until - valid_days - RECENT_DAYS, RECENT_WEIGHT, 1.0)
    booster = fit_xgb(X[tr], y[tr], X[va], y[va], weight=weight)
    s_va = booster.inplace_predict(X[va], iteration_range=(0, booster.best_iteration + 1))
    th = choose_thresholds(y[va], s_va, amount[va])
    return LiveModel(name, booster, th, perf(y[va], s_va, amount[va], th, valid_days))


def run(folder: str, out_dir: Path, docs: Path) -> dict:
    tx, Xdf = load_dataset(folder)
    X = Xdf.to_numpy(np.float32)
    y, amount = tx["is_fraud"].to_numpy(), tx["amount"].to_numpy(float)
    day = ((tx["ts"] - tx["ts"].min().normalize()).dt.days).to_numpy()
    last_day = int(day.max()) + 1
    models_dir = out_dir / "models"
    if models_dir.exists():
        for f in models_dir.glob("*.json"):
            f.unlink()

    def save(m: LiveModel, at_day: int, reason: str, train_until: int):
        card = {"version": m.version, "features": FEATURES, "best_iteration": m.booster.best_iteration,
                "thresholds": {"review": m.th.review, "block": m.th.block}, "test_metrics": m.baseline,
                "splits": {"train": [7, train_until]}, "params": XGB_PARAMS, "trained_at": f"day {at_day}"}
        registry.register(models_dir, m.booster, card, reason, at=f"day {at_day}")

    # ---- the first champion, exactly like Phase 2
    champion = train_model(X, y, amount, day, train_until=50, valid_days=9, name="v1-day50")
    save(champion, 50, "initial model, trained on days 8-41", 41)
    registry.promote(models_dir, champion.version, "initial deployment", at="day 50")
    original = champion
    original.scores = original.predict(X)

    challenger, shadow_start, retrain_due, checks = None, None, None, []
    events = [("day 50", "v1 goes live")]
    for T in range(FIRST_CHECK, last_day + 1, EVERY):
        wk = window(day, T - 7, T)                                          # traffic just seen (no labels)
        lab = window(day, T - 7 - LABEL_DELAY, T - LABEL_DELAY)             # latest week with labels
        ref = window(day, T - 7 - ROLLING_REFERENCE, T - 7)                 # the 4 weeks before it
        top = feature_drift(Xdf[ref].sample(min(60000, int(ref.sum())), random_state=0),
                            Xdf[wk].sample(min(30000, int(wk.sum())), random_state=0), top=3)
        s_psi = score_psi(champion.scores[ref], champion.scores[wk])
        flag_rate = float((champion.scores[wk] >= champion.th.review).mean())
        p = perf(y[lab], champion.scores[lab], amount[lab], champion.th, 7)
        recall_drop = champion.baseline["recall"] - p["recall"]
        pr_drop = champion.baseline["pr_auc"] - p["pr_auc"]
        perf_alert = recall_drop > RECALL_DROP or pr_drop > PR_AUC_DROP
        data_alert = s_psi > MAJOR or top[0][1] > MAJOR
        action = "none"

        # ---- a challenger in shadow whose shadow week is now fully labelled -> compare and decide
        if challenger is not None and T - LABEL_DELAY >= shadow_start + 7:
            sw = window(day, shadow_start, shadow_start + 7)
            pc = perf(y[sw], challenger.scores[sw], amount[sw], challenger.th, 7)
            pk = perf(y[sw], champion.scores[sw], amount[sw], champion.th, 7)
            summary = (f"shadow week days {shadow_start}-{shadow_start + 6}: cost ₹{pc['cost']:,.0f} vs ₹{pk['cost']:,.0f} "
                       f"(missed fraud ₹{pc['missed_rupees']:,.0f} vs ₹{pk['missed_rupees']:,.0f}), recall "
                       f"{pc['recall']:.0%} vs {pk['recall']:.0%}, PR-AUC {pc['pr_auc']:.3f} vs {pk['pr_auc']:.3f}, "
                       f"false alarms/day {pc['false_alarms_per_day']:.0f} vs {pk['false_alarms_per_day']:.0f}")
            if should_promote(pc, pk):
                registry.promote(models_dir, challenger.version, summary, at=f"day {T}")
                action = f"PROMOTED {challenger.version} ({summary})"
                events.append((f"day {T}", f"{challenger.version} promoted"))
                champion, challenger = challenger, None
            else:
                why = f"{summary}: not clearly better"
                registry.reject(models_dir, challenger.version, why, at=f"day {T}")
                action = f"rejected {challenger.version} ({why})"
                challenger = None
        # ---- a performance alert schedules a retrain one week later, so the new pattern has labelled examples
        elif retrain_due is not None and T >= retrain_due:
            labelled_until = T - LABEL_DELAY
            challenger = train_model(X, y, amount, day, train_until=labelled_until, valid_days=4,
                                     name=f"v2-day{T}", recent_weight=True)
            challenger.scores = challenger.predict(X)
            save(challenger, T, f"scheduled retrain after the day-{retrain_due - EVERY} performance alert; trained on "
                                f"days 8-{labelled_until - 5} (last {RECENT_DAYS} days weighted {RECENT_WEIGHT:.0f}x)",
                 labelled_until)
            shadow_start, retrain_due = T, None
            action = f"retrained {challenger.version} → shadow from day {T}"
            events.append((f"day {T}", f"{challenger.version} trained, shadow"))
        elif perf_alert and challenger is None and retrain_due is None:
            retrain_due = T + EVERY
            action = f"performance alert: collect a week of fresh labels, retrain on day {retrain_due}"
        elif data_alert:
            action = "investigate data drift (no retrain: performance is fine)" if not perf_alert else action

        checks.append({"day": T, "traffic": f"{T - 7}-{T - 1}", "labelled": f"{T - 7 - LABEL_DELAY}-{T - LABEL_DELAY - 1}",
                       "score_psi": s_psi, "top_feature": top[0][0], "top_feature_psi": top[0][1],
                       "flag_rate": flag_rate, "recall": p["recall"], "pr_auc": p["pr_auc"], "frauds": p["frauds"],
                       "perf_alert": perf_alert, "data_alert": data_alert, "action": action,
                       "champion": champion.version})

    # ---- hindsight: with ALL labels, how did "never retrain" compare with the monitored system?
    weeks = list(range(50, last_day - 6, 7))          # whole weeks only
    hindsight = []
    for a in weeks:
        w = window(day, a, a + 7)
        hindsight.append({"week": f"{a}-{min(a + 6, last_day - 1)}", "start": a,
                          "never_retrain": perf(y[w], original.scores[w], amount[w], original.th, 7),
                          "monitored": None})
    promoted_at = next((int(e[0].split()[1]) for e in events if "promoted" in e[1]), None)
    final = champion
    if final is not original:
        final.scores = final.scores if final.scores is not None else final.predict(X)
    for h in hindsight:
        live = final if promoted_at is not None and h["start"] >= promoted_at else original
        w = window(day, h["start"], h["start"] + 7)
        h["monitored"] = perf(y[w], live.scores[w], amount[w], live.th, 7)

    # which fraud got through, before / during / after the change in tactics (v1, full hindsight)
    periods = [(50, 64), (64, 71), (71, last_day)]
    scenario_table = []
    for ft in sorted(tx["fraud_type"].unique()):
        if not ft:
            continue
        row = [ft]
        for a, b in periods:
            m = window(day, a, b) & (tx["fraud_type"] == ft).to_numpy()
            row.append(float((original.scores[m] >= original.th.review).mean()) if m.any() else np.nan)
        scenario_table.append(tuple(row))

    result = {"checks": checks, "hindsight": hindsight, "events": events, "scenario_table": scenario_table,
              "promoted_at": promoted_at, "registry": registry.load(models_dir)}
    write_report(result, docs, last_day)
    (out_dir / "monitoring_result.json").write_text(json.dumps(
        {"checks": checks, "events": events, "promoted_at": promoted_at}, indent=1, default=float))
    return result


def write_report(r: dict, docs: Path, last_day: int) -> None:
    img = docs / "img"
    img.mkdir(parents=True, exist_ok=True)
    h = r["hindsight"]
    x = [w["start"] + 3.5 for w in h]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axvspan(51, 58, color="#F2CF5B", alpha=0.25, label="Diwali week (harmless)")
    ax.axvspan(64, last_day, color="#E45756", alpha=0.08, label="new fraud tactics")
    ax.plot(x, [w["never_retrain"]["recall"] * 100 for w in h], "o--", color="#9D9D9D", label="never retrain (v1 forever)")
    ax.plot(x, [w["monitored"]["recall"] * 100 for w in h], "o-", color="#4C78A8", lw=2, label="monitored system")
    for c in r["checks"]:
        if c["action"].startswith("retrained"):
            ax.axvline(c["day"], color="#F58518", ls=":", lw=1.5)
            ax.text(c["day"] + 0.4, 77, "retrain\n(shadow)", color="#F58518", fontsize=8)
        if c["action"].startswith("PROMOTED"):
            ax.axvline(c["day"], color="#54A24B", ls=":", lw=1.5)
            ax.text(c["day"] + 0.4, 77, "promote", color="#54A24B", fontsize=8)
    ax.set(xlabel="day", ylabel="% of fraud flagged (recall)", ylim=(75, 101), xlim=(50, last_day),
           title="Weekly recall with full hindsight labels")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(img / "monitoring_timeline.png", dpi=130)
    plt.close(fig)

    lines = [
        "# Monitoring report: drift, retraining, champion vs challenger",
        "",
        f"A {last_day}-day simulation with a harmless change (Diwali shopping, days 51-57) and a harmful one "
        f"(fraudsters switch tactics from day 64). Fraud labels arrive {LABEL_DELAY} days late. Each weekly check uses "
        "only what the team would know that day.",
        "",
        "## Weekly checks",
        "",
        "| Check day | Traffic days | Score PSI | Biggest feature shift (PSI) | Labelled days | Recall | PR-AUC | Action |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in r["checks"]:
        feat = DESCRIPTIONS.get(c["top_feature"], c["top_feature"])
        flags = (" ⚠️data" if c["data_alert"] else "") + (" ⚠️performance" if c["perf_alert"] else "")
        lines.append(f"| {c['day']}{flags} | {c['traffic']} | {c['score_psi']:.2f} ({level(c['score_psi'])}) | "
                     f"{feat}: {c['top_feature_psi']:.2f} | {c['labelled']} | {c['recall']:.0%} | {c['pr_auc']:.3f} | "
                     f"{c['action']} |")
    lines += ["", "![Weekly recall: never retrain vs monitored system](img/monitoring_timeline.png)", "",
              "## With full hindsight: never retrain vs the monitored system", "",
              "| Week (days) | Frauds | Recall: never retrain | Recall: monitored | PR-AUC: never retrain | PR-AUC: monitored |",
              "|---|---|---|---|---|---|"]
    for w in h:
        a, b = w["never_retrain"], w["monitored"]
        lines.append(f"| {w['week']} | {a['frauds']} | {a['recall']:.0%} | {b['recall']:.0%} | {a['pr_auc']:.3f} | {b['pr_auc']:.3f} |")
    if r["scenario_table"]:
        lines += ["", "## Which fraud got through? (share flagged by v1)", "",
                  f"| Scenario | Before new tactics (days 50-63) | First week of new tactics (64-70) | Later (71-{last_day - 1}) |",
                  "|---|---|---|---|"]
        lines += [f"| {n} | {a:.0%} | {b:.0%} | {c:.0%} |".replace("nan%", "–") for n, a, b, c in r["scenario_table"]]
    lines += ["", "## Registry events", "", "| When | Event | Version | Reason |", "|---|---|---|---|"]
    lines += [f"| {e['at']} | {e['event']} | {e['version']} | {e['reason']} |" for e in r["registry"]["events"]]
    (docs / "monitoring_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_drift")
    ap.add_argument("--out", default="experiments/drift")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    r = run(a.data, out, ROOT / "docs")
    for c in r["checks"]:
        print(f"day {c['day']:>3}: score PSI {c['score_psi']:.2f}, top feature {c['top_feature']} "
              f"{c['top_feature_psi']:.2f}, recall {c['recall']:.0%}, PR-AUC {c['pr_auc']:.3f} -> {c['action']}")
    print("report: docs/monitoring_report.md")


if __name__ == "__main__":
    main()
