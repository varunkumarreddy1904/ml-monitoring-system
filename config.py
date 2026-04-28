"""
Centralized configuration for the ML Monitoring System.

All thresholds, paths, and DB URLs live here so nothing is scattered
across modules. Values can be overridden via environment variables.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REFERENCE_DIR = DATA_DIR / "reference"
INCOMING_DIR = DATA_DIR / "incoming"
MLRUNS_DIR = BASE_DIR / "mlruns"

# ── Database ─────────────────────────────────────────────────────────────
MONITORING_DB_PATH = BASE_DIR / "monitoring.db"
MONITORING_DB_URL = f"sqlite:///{MONITORING_DB_PATH}"

MLFLOW_DB_PATH = BASE_DIR / "mlflow.db"
MLFLOW_BACKEND_URI = f"sqlite:///{MLFLOW_DB_PATH}"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
MLFLOW_ARTIFACT_ROOT = str(MLRUNS_DIR)

# ── MLflow Model Registry ───────────────────────────────────────────────
REGISTERED_MODEL_NAME = "adult_income_classifier"

# ── API ──────────────────────────────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))

# ── Drift Thresholds ────────────────────────────────────────────────────
# PSI: Population Stability Index
PSI_OK = 0.1          # below this → no drift
PSI_WARNING = 0.2     # between PSI_OK and PSI_WARNING → warning
# above PSI_WARNING → critical

# K-S test: Kolmogorov-Smirnov
KS_ALPHA = 0.05       # p-value below this → drift detected

# Performance
F1_DROP_THRESHOLD = 0.10  # >10% drop below baseline → critical

# Evidently: fraction of features that must drift to flag dataset-level drift
EVIDENTLY_DRIFT_SHARE = 0.5  # >50% features drifted → critical

# ── Alerting ─────────────────────────────────────────────────────────────
WEBHOOK_URL = os.getenv("WEBHOOK_URL", "")  # Slack or Discord webhook
ALERT_COOLDOWN_MINUTES = int(os.getenv("ALERT_COOLDOWN_MINUTES", "60"))

# ── Training ─────────────────────────────────────────────────────────────
RANDOM_SEED = 42
TEST_SIZE = 0.2
BASELINE_F1_KEY = "baseline_f1"  # stored in MLflow run params

# ── Dashboard ────────────────────────────────────────────────────────────
DASHBOARD_REFRESH_SECONDS = 30


def classify_psi(value: float) -> str:
    """Return 'ok', 'warning', or 'critical' based on PSI thresholds."""
    if value < PSI_OK:
        return "ok"
    elif value < PSI_WARNING:
        return "warning"
    return "critical"


def classify_ks(p_value: float) -> str:
    """Return 'ok' or 'critical' based on K-S p-value."""
    return "critical" if p_value < KS_ALPHA else "ok"


def classify_f1_drop(current_f1: float, baseline_f1: float) -> str:
    """Return 'ok', 'warning', or 'critical' based on F1 drop from baseline."""
    if baseline_f1 == 0:
        return "critical"
    drop = (baseline_f1 - current_f1) / baseline_f1
    if drop > F1_DROP_THRESHOLD:
        return "critical"
    elif drop > F1_DROP_THRESHOLD / 2:   # 5% drop → warning
        return "warning"
    return "ok"


def classify_evidently_drift(drift_share: float) -> str:
    """Return 'ok' or 'critical' based on Evidently drift share."""
    return "critical" if drift_share > EVIDENTLY_DRIFT_SHARE else "ok"
