"""
Drift detection engine.

Compares recent inference data against the reference distribution using:
  1. PSI (Population Stability Index) — per feature
  2. K-S test (Kolmogorov-Smirnov) — per numerical feature
  3. Evidently DataDriftPreset — overall dataset drift report

Results are written to the monitoring_metrics table. An Evidently HTML
report is saved to mlruns/ for embedding in the dashboard.

Can be run as a standalone script or called from the Airflow DAG.

Usage:
    python monitoring/drift_engine.py
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from scipy import stats

import config
from api.db import SessionLocal, InferenceLog, MonitoringMetric


# ── PSI Calculation ──────────────────────────────────────────────────────

def calculate_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """
    Population Stability Index between reference and current distributions.

    PSI = SUM( (actual_% - expected_%) * ln(actual_% / expected_%) )

    Uses equal-width bins from the reference distribution. Small epsilon
    is added to avoid log(0).
    """
    eps = 1e-4

    # Use reference distribution to define bin edges
    min_val = min(reference.min(), current.min())
    max_val = max(reference.max(), current.max())
    bin_edges = np.linspace(min_val, max_val, bins + 1)

    ref_counts, _ = np.histogram(reference, bins=bin_edges)
    cur_counts, _ = np.histogram(current, bins=bin_edges)

    # Convert to proportions
    ref_pct = ref_counts / len(reference) + eps
    cur_pct = cur_counts / len(current) + eps

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


def calculate_psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    """
    PSI for categorical features using value-count proportions.
    """
    eps = 1e-4
    all_categories = set(reference.unique()) | set(current.unique())

    ref_counts = reference.value_counts(normalize=True)
    cur_counts = current.value_counts(normalize=True)

    psi = 0.0
    for cat in all_categories:
        ref_pct = ref_counts.get(cat, 0) + eps
        cur_pct = cur_counts.get(cat, 0) + eps
        psi += (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)

    return float(psi)


# ── Main Drift Check ────────────────────────────────────────────────────

def run_drift_check(lookback_hours: int = 24) -> dict:
    """
    Compare recent inference data against reference distribution.

    Returns a summary dict with per-feature metrics and overall drift status.
    """
    # Load reference data
    ref_path = config.REFERENCE_DIR / "reference_data.csv"
    if not ref_path.exists():
        print("[drift] ERROR: Reference data not found. Run 'make train' first.")
        return {}

    meta_path = config.REFERENCE_DIR / "feature_metadata.json"
    with open(meta_path) as f:
        meta = json.load(f)

    ref_df = pd.read_csv(ref_path)
    num_features = meta["num_features"]
    cat_features = meta["cat_features"]

    # Load recent inference logs
    db = SessionLocal()
    try:
        cutoff = datetime.utcnow() - timedelta(hours=lookback_hours)
        recent_logs = db.query(InferenceLog).filter(
            InferenceLog.timestamp >= cutoff
        ).all()

        if len(recent_logs) < 10:
            print(f"[drift] Only {len(recent_logs)} recent logs (need >= 10). Skipping.")
            return {"skipped": True, "reason": "insufficient_data"}

        # Parse features from JSON into a DataFrame
        feature_dicts = [json.loads(log.features) for log in recent_logs]
        current_df = pd.DataFrame(feature_dicts)
        model_version = recent_logs[0].model_version

        print(f"[drift] Comparing {len(current_df)} recent rows vs {len(ref_df)} reference rows")

        results = {}
        drifted_count = 0
        total_features = 0

        # Numerical features: PSI + K-S test
        for feat in num_features:
            if feat not in current_df.columns or feat not in ref_df.columns:
                continue

            ref_vals = pd.to_numeric(ref_df[feat], errors="coerce").dropna().values
            cur_vals = pd.to_numeric(current_df[feat], errors="coerce").dropna().values

            if len(cur_vals) == 0 or len(ref_vals) == 0:
                continue

            total_features += 1

            # PSI
            psi_val = calculate_psi(ref_vals, cur_vals)
            psi_status = config.classify_psi(psi_val)

            # K-S test
            ks_stat, ks_pvalue = stats.ks_2samp(ref_vals, cur_vals)
            ks_status = config.classify_ks(ks_pvalue)

            if psi_status == "critical" or ks_status == "critical":
                drifted_count += 1

            results[feat] = {
                "type": "numerical",
                "psi": psi_val,
                "psi_status": psi_status,
                "ks_pvalue": ks_pvalue,
                "ks_status": ks_status,
            }

            # Write to monitoring_metrics
            _write_metric(db, "psi", feat, psi_val, psi_status, model_version)
            _write_metric(db, "ks_pvalue", feat, ks_pvalue, ks_status, model_version)

        # Categorical features: PSI only
        for feat in cat_features:
            if feat not in current_df.columns or feat not in ref_df.columns:
                continue

            total_features += 1
            ref_series = ref_df[feat].astype(str)
            cur_series = current_df[feat].astype(str)

            psi_val = calculate_psi_categorical(ref_series, cur_series)
            psi_status = config.classify_psi(psi_val)

            if psi_status == "critical":
                drifted_count += 1

            results[feat] = {
                "type": "categorical",
                "psi": psi_val,
                "psi_status": psi_status,
            }
            _write_metric(db, "psi", feat, psi_val, psi_status, model_version)

        # Overall drift share (Evidently-style metric)
        drift_share = drifted_count / total_features if total_features > 0 else 0.0
        drift_share_status = config.classify_evidently_drift(drift_share)
        _write_metric(db, "evidently_drift_share", None, drift_share, drift_share_status, model_version)

        # Try generating Evidently HTML report
        _generate_evidently_report(ref_df, current_df, num_features, cat_features)

        db.commit()

        summary = {
            "total_features": total_features,
            "drifted_features": drifted_count,
            "drift_share": drift_share,
            "drift_share_status": drift_share_status,
            "model_version": model_version,
            "n_recent_rows": len(current_df),
            "per_feature": results,
        }

        print(f"[drift] Results: {drifted_count}/{total_features} features drifted "
              f"(share={drift_share:.2f}, status={drift_share_status})")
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


def _generate_evidently_report(
    ref_df: pd.DataFrame,
    current_df: pd.DataFrame,
    num_features: list[str],
    cat_features: list[str],
) -> None:
    """
    Generate an Evidently DataDriftPreset HTML report.
    Saved to data/incoming/drift_report.html for dashboard embedding.
    Supports Evidently v0.7.x (legacy API) and older versions.
    """
    report_path = config.INCOMING_DIR / "drift_report.html"

    # ── Try Evidently legacy API (works in v0.7.x) ───────────────────────
    try:
        from evidently.legacy.report import Report as LegacyReport
        from evidently.legacy.metric_preset import DataDriftPreset as LegacyDataDrift

        shared_cols = [c for c in ref_df.columns if c in current_df.columns and c != "target"]
        ref_subset = ref_df[shared_cols].head(5000).copy()
        cur_subset = current_df[shared_cols].copy()

        report = LegacyReport(metrics=[LegacyDataDrift()])
        report.run(reference_data=ref_subset, current_data=cur_subset)
        report.save_html(str(report_path))
        print(f"[drift] Evidently HTML report saved to {report_path}")
        return
    except Exception as e:
        pass  # Fall through to plain HTML fallback

    # ── Fallback: generate a plain HTML summary of PSI results ───────────
    try:
        rows = ""
        for feat in num_features + cat_features:
            if feat in ref_df.columns and feat in current_df.columns:
                ref_vals = ref_df[feat].dropna()
                cur_vals = current_df[feat].dropna()
                if len(ref_vals) > 0 and len(cur_vals) > 0:
                    ref_mean = float(ref_vals.mean()) if feat in num_features else float("nan")
                    cur_mean = float(cur_vals.mean()) if feat in num_features else float("nan")
                    rows += f"<tr><td>{feat}</td><td>{ref_mean:.3f}</td><td>{cur_mean:.3f}</td></tr>"

        html = f"""<!DOCTYPE html>
<html>
<head>
  <title>Drift Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; padding: 20px; background: #1a1a2e; color: #eee; }}
    h1 {{ color: #e94560; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #444; padding: 8px 12px; text-align: left; }}
    th {{ background: #16213e; color: #0f3460; }}
    tr:nth-child(even) {{ background: #16213e; }}
  </style>
</head>
<body>
  <h1>Drift Detection Report</h1>
  <p>Reference rows: {len(ref_df)} | Current rows: {len(current_df)}</p>
  <table>
    <tr><th>Feature</th><th>Reference Mean</th><th>Current Mean</th></tr>
    {rows}
  </table>
</body>
</html>"""
        report_path.write_text(html, encoding="utf-8")
        print(f"[drift] Fallback HTML drift summary saved to {report_path}")
    except Exception as e2:
        print(f"[drift] WARNING: Could not generate any drift report: {e2}")


# ── CLI entry point ─────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run drift detection")
    parser.add_argument("--hours", type=float, default=24,
                        help="Lookback window in hours (default: 24)")
    args = parser.parse_args()

    results = run_drift_check(lookback_hours=args.hours)
    if results and not results.get("skipped"):
        print("\nPer-feature results:")
        for feat, info in results.get("per_feature", {}).items():
            print(f"  {feat}: PSI={info['psi']:.4f} ({info['psi_status']})", end="")
            if "ks_pvalue" in info:
                print(f", KS p={info['ks_pvalue']:.4f} ({info['ks_status']})", end="")
            print()
