"""
Performance tracker: computes rolling F1 and accuracy on labeled inference logs.

Joins predicted labels with ground-truth labels (backfilled via /feedback)
to compute classification metrics. Writes results to monitoring_metrics.

Can be run as a standalone script or called from the Airflow DAG.

Usage:
    python monitoring/performance_tracker.py
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

import config
from api.db import SessionLocal, InferenceLog, MonitoringMetric


def compute_performance(lookback_hours: int = 24) -> dict:
    """
    Compute F1 and accuracy on recent labeled predictions.

    Only considers rows where label_actual is not NULL (i.e., feedback
    has been provided). Returns an empty dict if fewer than 10 labeled
    rows are available.
    """
    db = SessionLocal()
    try:
        cutoff = datetime.utcnow() - timedelta(hours=lookback_hours)

        labeled_logs = db.query(InferenceLog).filter(
            InferenceLog.timestamp >= cutoff,
            InferenceLog.label_actual.isnot(None),
        ).all()

        if len(labeled_logs) < 10:
            print(f"[perf] Only {len(labeled_logs)} labeled rows (need >= 10). Skipping.")
            return {"skipped": True, "reason": "insufficient_labeled_data"}

        y_true = [log.label_actual for log in labeled_logs]
        y_pred = [log.predicted_class for log in labeled_logs]
        model_version = labeled_logs[0].model_version

        f1 = f1_score(y_true, y_pred, average="binary", zero_division=0)
        accuracy = accuracy_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

        # Load baseline F1 for comparison
        meta_path = config.REFERENCE_DIR / "feature_metadata.json"
        baseline_f1 = 0.0
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            baseline_f1 = meta.get("baseline_f1", 0.0)

        f1_status = config.classify_f1_drop(f1, baseline_f1)
        acc_status = "ok"  # accuracy is informational, not a trigger

        # Write metrics
        _write_metric(db, "f1", None, f1, f1_status, model_version)
        _write_metric(db, "accuracy", None, accuracy, acc_status, model_version)
        db.commit()

        summary = {
            "f1": f1,
            "f1_status": f1_status,
            "accuracy": accuracy,
            "baseline_f1": baseline_f1,
            "n_labeled": len(labeled_logs),
            "model_version": model_version,
            "confusion_matrix": cm.tolist(),
        }

        f1_drop_pct = ((baseline_f1 - f1) / baseline_f1 * 100) if baseline_f1 > 0 else 0
        print(f"[perf] F1={f1:.4f} (baseline={baseline_f1:.4f}, drop={f1_drop_pct:.1f}%, "
              f"status={f1_status}), accuracy={accuracy:.4f}, n={len(labeled_logs)}")
        print(f"[perf] Confusion matrix:\n{cm}")

        return summary

    finally:
        db.close()


def _write_metric(
    db, metric_name: str, feature_name: str | None,
    value: float, status: str, model_version: str,
) -> None:
    """Insert a row into monitoring_metrics."""
    metric = MonitoringMetric(
        metric_name=metric_name,
        feature_name=feature_name,
        value=value,
        status=status,
        model_version=model_version,
    )
    db.add(metric)


# ── CLI entry point ─────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Compute performance metrics")
    parser.add_argument("--hours", type=float, default=24,
                        help="Lookback window in hours (default: 24)")
    args = parser.parse_args()

    results = compute_performance(lookback_hours=args.hours)
    if results and not results.get("skipped"):
        print(f"\nSummary: F1={results['f1']:.4f}, Acc={results['accuracy']:.4f}, "
              f"Status={results['f1_status']}")
