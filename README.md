# ML Monitoring & Drift Detection System

A production-grade, locally-runnable ML monitoring system using a Hub-and-Spoke architecture. Train a model, serve predictions via API, detect data drift, track performance, auto-retrain on degradation, and visualize everything in a dashboard.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Streamlit Dashboard                         │
│                  (Overview · Drift · Performance · Registry)       │
└──────────────────────────────┬──────────────────────────────────────┘
                               │ polls SQLite + MLflow
┌──────────────┐   ┌──────────┴──────────┐   ┌───────────────────┐
│  Traffic     │──▶│   FastAPI /predict   │──▶│  inference_logs   │
│  Simulator   │   │   /health /feedback  │   │  (SQLite)         │
└──────────────┘   └─────────────────────┘   └────────┬──────────┘
                                                       │
                   ┌───────────────────────────────────┘
                   ▼
┌──────────────────────────────────────────────────────────────────┐
│                    Apache Airflow DAG (daily)                    │
│  ┌────────────┐  ┌────────────┐  ┌─────────┐  ┌──────────────┐ │
│  │ Drift      │─▶│ Performance│─▶│ Alerter │─▶│ Retrain      │ │
│  │ Engine     │  │ Tracker    │  │         │  │ (conditional)│ │
│  └────────────┘  └────────────┘  └─────────┘  └──────────────┘ │
└──────────────────────────────────────────────────────────────────┘
                   │                              │
                   ▼                              ▼
          monitoring_metrics              MLflow Registry
             (SQLite)                  (sqlite + ./mlruns)
```

## Dataset: UCI Adult Income

**Why this dataset?** The Adult Income dataset is available directly via `sklearn.datasets.fetch_openml`, avoiding any manual CSV download. It has a good mix of numerical and categorical features (14 features, ~48K rows), making it ideal for demonstrating both PSI (categorical) and K-S (numerical) drift detection. Binary classification target: income ≤50K vs >50K.

## Quick Start

```bash
# 1. Setup
make install        # creates venv, installs dependencies
make init-db        # creates monitoring.db with tables
make train          # trains baseline model, registers in MLflow

# 2. Run services (each in its own terminal, activate venv first)
make run-mlflow     # http://localhost:5000
make run-api        # http://localhost:8000
make run-airflow    # http://localhost:8080  (Linux/WSL2 only)
make run-dashboard  # http://localhost:8501

# 3. Simulate traffic
make simulate       # 500 normal requests
make simulate-drift # 500 requests with injected drift
```

### Windows Users

On Windows (without WSL2), use `make install-win` instead of `make install`, and run individual Python commands directly:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python scripts/init_db.py
python training/train_baseline.py
```

**Airflow** does not run natively on Windows. Use `python scripts/run_dag_manually.py` as a fallback (see below).

## Drift Detection Thresholds

| Metric | OK | Warning | Critical | Rationale |
|--------|-----|---------|----------|-----------|
| PSI | < 0.1 | 0.1 – 0.2 | > 0.2 | Industry standard for population stability |
| K-S p-value | ≥ 0.05 | — | < 0.05 | Standard statistical significance level |
| F1 drop | ≤ 10% | — | > 10% | Meaningful performance degradation |
| Evidently drift share | ≤ 50% | — | > 50% | Majority of features drifting = dataset shift |

## How to Trigger Drift

```bash
make simulate-drift
```

This shifts numerical features (e.g., `age += 15`, `hours_per_week *= 1.5`) and flips categorical distributions, simulating a real-world covariate shift.

## How to View Alerts

- **Console:** Alert messages print to stdout in the Airflow worker logs.
- **Webhook:** Set `WEBHOOK_URL` in `.env` to a Slack/Discord incoming webhook URL.
- **Dashboard:** The Overview tab shows a traffic-light status indicator.

## Why No Docker?

This system is intentionally designed to run in a single Python virtual environment:

1. **Simplicity:** No container orchestration, no Docker daemon, no image builds.
2. **Transparency:** Every process is visible via standard OS tools (Task Manager, `ps`).
3. **Development speed:** No rebuild cycle — edit code, restart the service.
4. **Accessibility:** Works on any machine with Python 3.10+ (no Docker Desktop license needed).
5. **Educational:** Students and learners can inspect every component directly.

The tradeoff is manual process management (4 terminals), which the Makefile's `start-all` target documents clearly.

## Design Decisions

- **SQLite over Postgres:** Single-file database, zero configuration, sufficient for single-node monitoring. The `check_same_thread=False` flag handles FastAPI's threading model.
- **Evidently + custom PSI/K-S:** Evidently provides rich HTML reports; custom PSI and K-S functions give granular per-feature control and are easier to unit test.
- **Champion/Challenger retraining:** New models only get promoted if they beat the current champion's F1 score, preventing regression from automated retraining.

## Running Tests

```bash
make test
# or
pytest tests/ -v
```

## Tech Stack

| Component | Tool |
|-----------|------|
| ML | scikit-learn, pandas, numpy |
| Inference API | FastAPI + Uvicorn |
| Database | SQLite via SQLAlchemy |
| Drift Detection | Evidently AI + PSI + K-S |
| Experiment Tracking | MLflow |
| Orchestration | Apache Airflow |
| Dashboard | Streamlit |
| Alerting | Webhook + console |

## License

MIT
