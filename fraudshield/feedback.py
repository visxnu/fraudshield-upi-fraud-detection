"""Analyst feedback: every human decision on a flagged payment becomes a training label.

    model flags a payment for review ──► analyst: "confirmed fraud" or "legitimate"
                                     ──► stored here ──► export ──► next retraining (Phase 4 loop)

This closes the loop: in production, analyst decisions and customer disputes are the main
source of fraud labels (the "label delay" in Phase 4 is exactly the time this takes).
SQLite (standard library) keeps it dependency-free; one file, safe for one server process.
"""
import csv
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    txn_id       TEXT PRIMARY KEY,
    label        TEXT NOT NULL CHECK (label IN ('fraud', 'legit')),
    note         TEXT,
    model_score  REAL,
    model_decision TEXT,
    model_version TEXT,
    actual       TEXT,           -- ground truth, known only in the replay demo (for measuring analysts)
    resolved_at  TEXT NOT NULL
)"""


class FeedbackStore:
    def __init__(self, path: Path | str = ":memory:"):
        self._lock = threading.Lock()
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute(SCHEMA)
        self._db.commit()

    def resolve(self, txn_id: str, label: str, note: str, decision: dict) -> dict:
        row = (txn_id, label, note[:500], decision.get("score"), decision.get("decision"),
               decision.get("model_version"), decision.get("actual"), datetime.now().isoformat(timespec="seconds"))
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO feedback VALUES (?,?,?,?,?,?,?,?)", row)
            self._db.commit()
        return {"txn_id": txn_id, "label": label, "resolved_at": row[-1]}

    def resolved_ids(self) -> set[str]:
        with self._lock:
            return {r[0] for r in self._db.execute("SELECT txn_id FROM feedback")}

    def stats(self) -> dict:
        with self._lock:
            rows = self._db.execute("SELECT label, actual FROM feedback").fetchall()
        known = [(lab, act) for lab, act in rows if act]
        return {
            "resolved": len(rows),
            "confirmed_fraud": sum(lab == "fraud" for lab, _ in rows),
            "marked_legit": sum(lab == "legit" for lab, _ in rows),
            # replay demo only: how often the analyst agreed with the ground truth
            "analyst_accuracy": round(sum(lab == act for lab, act in known) / len(known), 3) if known else None,
        }

    def export_csv(self, path: Path) -> int:
        """Labels for the next retraining run."""
        with self._lock:
            rows = self._db.execute("SELECT txn_id, label, model_score, model_decision, model_version, resolved_at "
                                    "FROM feedback ORDER BY resolved_at").fetchall()
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["txn_id", "label", "model_score", "model_decision", "model_version", "resolved_at"])
            w.writerows(rows)
        return len(rows)
