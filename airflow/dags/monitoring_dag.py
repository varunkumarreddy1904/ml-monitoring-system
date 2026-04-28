"""
Airflow DAG: ML Monitoring Pipeline.

Runs daily (or on-demand) and executes the following tasks in order:
  A. drift_check    — compare recent logs vs reference distribution
  B. perf_check     — compute F1/accuracy on labeled predictions
  C. alert_check    — fire alerts on critical metrics
  D. retrain_branch — decide whether retraining is needed
  E. retrain        — run champion/challenger retraining (conditional)

Requires AIRFLOW_HOME to be set to the airflow/airflow_home directory.
Does NOT run on Windows natively — use scripts/run_dag_manually.py instead.
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator

import sys
from pathlib import Path

# Add project root to path so monitoring modules can be imported
project_root = str(Path(__file__).resolve().parent.parent.parent)
sys.path.insert(0, project_root)


default_args = {
    "owner": "mlops",
    "depends_on_past": False,
    "email_on_failure": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


def _run_drift_check(**kwargs):
    """Task A: Run drift detection."""
    from monitoring.drift_engine import run_drift_check
    results = run_drift_check(lookback_hours=24)
    # Push results to XCom for downstream tasks
    kwargs["ti"].xcom_push(key="drift_results", value=results)
    return results


def _run_perf_check(**kwargs):
    """Task B: Compute performance metrics."""
    from monitoring.performance_tracker import compute_performance
    results = compute_performance(lookback_hours=24)
    kwargs["ti"].xcom_push(key="perf_results", value=results)
    return results


def _run_alert_check(**kwargs):
    """Task C: Check metrics and fire alerts."""
    from monitoring.alerter import check_and_alert
    return check_and_alert(lookback_hours=24)


def _should_retrain(**kwargs):
    """
    Task D (BranchOperator): Decide whether to retrain.
    Triggers retraining if PSI > 0.2 OR F1 dropped > 10% below baseline.
    """
    ti = kwargs["ti"]
    drift_results = ti.xcom_pull(key="drift_results", task_ids="drift_check")
    perf_results = ti.xcom_pull(key="perf_results", task_ids="perf_check")

    should_retrain = False

    # Check drift
    if drift_results and not drift_results.get("skipped"):
        if drift_results.get("drift_share_status") == "critical":
            print("[branch] Drift share is critical — triggering retrain.")
            should_retrain = True

    # Check performance
    if perf_results and not perf_results.get("skipped"):
        if perf_results.get("f1_status") == "critical":
            print("[branch] F1 is critical — triggering retrain.")
            should_retrain = True

    if should_retrain:
        return "retrain"
    else:
        print("[branch] No retrain needed — skipping.")
        return "skip_retrain"


with DAG(
    dag_id="ml_monitoring_pipeline",
    default_args=default_args,
    description="Daily ML monitoring: drift check, performance check, alerting, conditional retrain",
    schedule_interval="@daily",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ml-monitoring"],
) as dag:

    drift_check = PythonOperator(
        task_id="drift_check",
        python_callable=_run_drift_check,
    )

    perf_check = PythonOperator(
        task_id="perf_check",
        python_callable=_run_perf_check,
    )

    alert_check = PythonOperator(
        task_id="alert_check",
        python_callable=_run_alert_check,
    )

    retrain_branch = BranchPythonOperator(
        task_id="retrain_branch",
        python_callable=_should_retrain,
    )

    retrain = PythonOperator(
        task_id="retrain",
        python_callable=lambda: __import__("training.retrain", fromlist=["run_retrain"]).run_retrain(),
    )

    skip_retrain = EmptyOperator(
        task_id="skip_retrain",
    )

    # Task dependencies: A → B → C → D → (E or skip)
    drift_check >> perf_check >> alert_check >> retrain_branch
    retrain_branch >> [retrain, skip_retrain]
