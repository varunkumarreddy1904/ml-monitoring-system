# ──────────────────────────────────────────────────────────────────────────
# ML Monitoring System — Makefile
# Replaces Docker Compose: each target runs a single service or action.
# On Windows, use Git Bash or WSL2 to run these targets.
# ──────────────────────────────────────────────────────────────────────────

.PHONY: install init-db train run-api run-mlflow run-airflow run-dashboard \
        simulate simulate-drift start-all clean test

# ── Setup ────────────────────────────────────────────────────────────────

install:
	python -m venv venv
	. venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt

install-win:
	python -m venv venv
	venv\Scripts\pip install --upgrade pip && venv\Scripts\pip install -r requirements.txt

init-db:
	python scripts/init_db.py

train:
	python training/train_baseline.py

# ── Services ─────────────────────────────────────────────────────────────

run-mlflow:
	mlflow server --backend-store-uri sqlite:///mlflow.db \
	  --default-artifact-root ./mlruns --host 0.0.0.0 --port 5000

run-api:
	uvicorn api.main:app --reload --port 8000

run-airflow:
	AIRFLOW_HOME=$(PWD)/airflow/airflow_home airflow standalone

run-dashboard:
	streamlit run dashboard/streamlit_app.py --server.port 8501

# ── Simulation ───────────────────────────────────────────────────────────

simulate:
	python simulation/traffic_simulator.py --requests 500

simulate-drift:
	python simulation/traffic_simulator.py --requests 500 --drift

# ── Testing ──────────────────────────────────────────────────────────────

test:
	pytest tests/ -v

# ── Cleanup ──────────────────────────────────────────────────────────────

clean:
	rm -f monitoring.db mlflow.db
	rm -rf mlruns/ airflow/airflow_home/

clean-win:
	if exist monitoring.db del monitoring.db
	if exist mlflow.db del mlflow.db
	if exist mlruns rmdir /s /q mlruns
	if exist airflow\airflow_home rmdir /s /q airflow\airflow_home

# ── Convenience ──────────────────────────────────────────────────────────

start-all:
	@echo "Open 4 terminals (each with 'source venv/bin/activate' or 'venv\\Scripts\\activate'):"
	@echo "  Terminal 1: make run-mlflow"
	@echo "  Terminal 2: make run-api"
	@echo "  Terminal 3: make run-airflow"
	@echo "  Terminal 4: make run-dashboard"
