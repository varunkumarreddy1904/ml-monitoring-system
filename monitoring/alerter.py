"""
Alerting module: checks latest metrics and fires alerts.

Reads the most recent metrics from monitoring_metrics and triggers
alerts when any metric is in 'critical' status. Alerts go to:
  1. Console (stdout) — always
  2. Webhook (Slack/Discord) — if WEBHOOK_URL is configured in .env

Can be run as a standalone script or called from the Airflow DAG.

Usage:
    python monitoring/alerter.py
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import json
import requests as http_requests
from datetime import datetime, timedelta

import config
from api.db import SessionLocal, MonitoringMetric


def check_and_alert(lookback_hours: int = 24) -> dict:
    """
    Read the latest monitoring metrics and fire alerts for critical ones.

    Returns a summary of which alerts were triggered.
    """
    db = SessionLocal()
    try:
        cutoff = datetime.utcnow() - timedelta(hours=lookback_hours)

        # Get latest metrics
        recent_metrics = db.query(MonitoringMetric).filter(
            MonitoringMetric.timestamp >= cutoff,
        ).order_by(MonitoringMetric.timestamp.desc()).all()

        if not recent_metrics:
            print("[alerter] No recent metrics found. Nothing to alert on.")
            return {"alerts_fired": 0}

        # Collect critical and warning alerts
        critical_alerts = []
        warning_alerts = []

        for metric in recent_metrics:
            if metric.status == "critical":
                critical_alerts.append(metric)
            elif metric.status == "warning":
                warning_alerts.append(metric)

        # Deduplicate by (metric_name, feature_name) — keep most recent
        seen = set()
        unique_critical = []
        for m in critical_alerts:
            key = (m.metric_name, m.feature_name)
            if key not in seen:
                seen.add(key)
                unique_critical.append(m)

        seen = set()
        unique_warning = []
        for m in warning_alerts:
            key = (m.metric_name, m.feature_name)
            if key not in seen:
                seen.add(key)
                unique_warning.append(m)

        # Console alerts
        if unique_critical:
            print(f"\n{'='*60}")
            print(f"  CRITICAL ALERTS ({len(unique_critical)})")
            print(f"{'='*60}")
            for m in unique_critical:
                feat = m.feature_name or "(model-level)"
                print(f"  [CRITICAL] {m.metric_name} on {feat}: {m.value:.4f}")
            print(f"{'='*60}\n")

        if unique_warning:
            print(f"  WARNINGS ({len(unique_warning)}):")
            for m in unique_warning:
                feat = m.feature_name or "(model-level)"
                print(f"  [WARNING] {m.metric_name} on {feat}: {m.value:.4f}")

        # Webhook alerts (Slack/Discord)
        if unique_critical and config.WEBHOOK_URL:
            _send_webhook(unique_critical)

        summary = {
            "alerts_fired": len(unique_critical),
            "warnings": len(unique_warning),
            "critical_metrics": [
                {
                    "metric": m.metric_name,
                    "feature": m.feature_name,
                    "value": m.value,
                }
                for m in unique_critical
            ],
        }

        print(f"[alerter] Summary: {len(unique_critical)} critical, "
              f"{len(unique_warning)} warnings")
        return summary

    finally:
        db.close()


def _send_webhook(critical_metrics: list[MonitoringMetric]) -> None:
    """
    Send alert payload to configured webhook URL.
    Format works with both Slack and Discord incoming webhooks.
    """
    lines = [f"*{m.metric_name}* on {m.feature_name or 'model'}: `{m.value:.4f}`"
             for m in critical_metrics[:10]]  # cap at 10 to avoid payload limits

    payload = {
        "text": (
            f":rotating_light: *ML Monitoring Alert* :rotating_light:\n"
            f"*{len(critical_metrics)} critical metric(s) detected*\n\n"
            + "\n".join(lines)
            + f"\n\nModel version: {critical_metrics[0].model_version}"
            + f"\nTimestamp: {datetime.utcnow().isoformat()}"
        ),
        # Discord uses "content" instead of "text"
        "content": (
            f"**ML Monitoring Alert**\n"
            f"**{len(critical_metrics)} critical metric(s) detected**\n\n"
            + "\n".join(lines).replace("*", "**").replace("`", "`")
        ),
    }

    try:
        resp = http_requests.post(
            config.WEBHOOK_URL,
            json=payload,
            timeout=10,
        )
        if resp.status_code in (200, 204):
            print(f"[alerter] Webhook sent successfully to {config.WEBHOOK_URL[:50]}...")
        else:
            print(f"[alerter] Webhook failed: {resp.status_code} {resp.text[:200]}")
    except Exception as e:
        print(f"[alerter] Webhook error: {e}")


# ── CLI entry point ─────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Check metrics and fire alerts")
    parser.add_argument("--hours", type=float, default=24,
                        help="Lookback window in hours (default: 24)")
    args = parser.parse_args()

    results = check_and_alert(lookback_hours=args.hours)
