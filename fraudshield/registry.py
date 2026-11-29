"""A small model registry: every model version, which one is live, and why it changed.

    models/
      fraud_xgb_<version>.json     the XGBoost model
      model_card_<version>.json    features, thresholds, metrics, training window
      champion.json                {"version": ...}  <- what the scoring API loads
      registry.json                all versions with status, plus an append-only event log

Statuses: champion (live, makes decisions) · challenger (scored in shadow, decides nothing)
          · rejected (lost the comparison) · retired (a former champion).
The event log answers the auditor's question "which model blocked this payment, and why was it live?".
"""
import json
from datetime import datetime
from pathlib import Path

import xgboost as xgb


def _path(model_dir: Path) -> Path:
    return Path(model_dir) / "registry.json"


def load(model_dir: Path) -> dict:
    p = _path(model_dir)
    return json.loads(p.read_text()) if p.exists() else {"champion": None, "models": {}, "events": []}


def _save(model_dir: Path, reg: dict) -> None:
    _path(model_dir).write_text(json.dumps(reg, indent=1))


def _event(reg: dict, event: str, version: str, reason: str, at: str | None) -> None:
    reg["events"].append({"at": at or datetime.now().isoformat(timespec="seconds"), "event": event,
                          "version": version, "reason": reason})


def register(model_dir: Path, booster: xgb.Booster, card: dict, reason: str, at: str | None = None) -> str:
    """Save a new model as a challenger. It decides nothing until promoted."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    version = card["version"]
    card = {**card, "model_file": f"fraud_xgb_{version}.json"}
    booster.save_model(model_dir / card["model_file"])
    (model_dir / f"model_card_{version}.json").write_text(json.dumps(card, indent=1))
    reg = load(model_dir)
    reg["models"][version] = {"status": "challenger", "created": at or card.get("trained_at"),
                              "train_window": card.get("splits", {}).get("train"),
                              "test_metrics": {k: card.get("test_metrics", {}).get(k) for k in ("pr_auc", "recall")}}
    _event(reg, "registered", version, reason, at)
    _save(model_dir, reg)
    return version


def promote(model_dir: Path, version: str, reason: str, at: str | None = None) -> None:
    """Make `version` the live model; the previous champion is retired. The API loads champion.json."""
    reg = load(model_dir)
    if version not in reg["models"]:
        raise KeyError(f"unknown model version {version}")
    old = reg.get("champion")
    if old and old != version:
        reg["models"][old]["status"] = "retired"
        _event(reg, "retired", old, f"replaced by {version}", at)
    reg["models"][version]["status"] = "champion"
    reg["champion"] = version
    _event(reg, "promoted", version, reason, at)
    _save(model_dir, reg)
    (Path(model_dir) / "champion.json").write_text(json.dumps({"version": version}, indent=1))


def reject(model_dir: Path, version: str, reason: str, at: str | None = None) -> None:
    reg = load(model_dir)
    reg["models"][version]["status"] = "rejected"
    _event(reg, "rejected", version, reason, at)
    _save(model_dir, reg)
