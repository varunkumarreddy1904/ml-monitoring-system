"""
Windows fallback: Run the monitoring DAG tasks sequentially in plain Python.

Apache Airflow does not support Windows natively. This script replicates
the DAG logic as a simple sequential pipeline that can be run directly.

Usage:
    python scripts/run_dag_manually.py
    python scripts/run_dag_manually.py --hours 720   # wider lookback window
"""

import sys
from pathlib import Path

# Ensure project root is importable
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import argparse


def main():
    parser = argparse.ArgumentParser(
        description="Run monitoring pipeline tasks sequentially (Airflow fallback)"
    )
    parser.add_argument("--hours", type=float, default=24,
                        help="Lookback window in hours (default: 24)")
    args = parser.parse_args()

    hours = args.hours
    print(f"{'='*60}")
    print(f"  ML Monitoring Pipeline (manual run)")
    print(f"  Lookback: {hours} hours")
    print(f"{'='*60}\n")

    # Task A: Drift check
    print("[Step 1/4] Running drift detection...")
    from monitoring.drift_engine import run_drift_check
    drift_results = run_drift_check(lookback_hours=hours)
    print()

    # Task B: Performance check
    print("[Step 2/4] Running performance check...")
    from monitoring.performance_tracker import compute_performance
    perf_results = compute_performance(lookback_hours=hours)
    print()

    # Task C: Alert check
    print("[Step 3/4] Checking alerts...")
    from monitoring.alerter import check_and_alert
    alert_results = check_and_alert(lookback_hours=hours)
    print()

    # Task D: Retrain decision
    print("[Step 4/4] Evaluating retrain decision...")
    should_retrain = False

    if drift_results and not drift_results.get("skipped"):
        if drift_results.get("drift_share_status") == "critical":
            print("  -> Drift share is critical.")
            should_retrain = True

    if perf_results and not perf_results.get("skipped"):
        if perf_results.get("f1_status") == "critical":
            print("  -> F1 is critical.")
            should_retrain = True

    if should_retrain:
        print("\n  DECISION: Triggering retraining...\n")
        from training.retrain import run_retrain
        retrain_results = run_retrain()
        print(f"\n  Retrain result: {retrain_results}")
    else:
        print("\n  DECISION: No retraining needed. All clear.\n")

    print(f"{'='*60}")
    print("  Pipeline complete.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
