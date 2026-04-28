"""
Retrain module: champion/challenger model comparison.

Retrains a new model on the latest reference data and compares it
against the current Production model. The new model only gets promoted
to Production if its F1 score meets or exceeds the champion's.

This prevents automated retraining from degrading model quality.

Usage:
    python training/retrain.py
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, accuracy_score

import mlflow
import mlflow.sklearn

import config
from training.train_baseline import build_preprocessor


def run_retrain() -> dict:
    """
    Retrain a challenger model and compare against the current champion.

    Returns a dict with:
      - promoted: bool (whether challenger was promoted)
      - champion_f1: float
      - challenger_f1: float
      - new_version: str (if promoted)
    """
    mlflow.set_tracking_uri(config.MLFLOW_BACKEND_URI)

    # Load reference data (same data as original training for consistency)
    ref_path = config.REFERENCE_DIR / "reference_data.csv"
    if not ref_path.exists():
        print("[retrain] ERROR: Reference data not found.")
        return {"promoted": False, "error": "no_reference_data"}

    meta_path = config.REFERENCE_DIR / "feature_metadata.json"
    with open(meta_path) as f:
        meta = json.load(f)

    df_ref = pd.read_csv(ref_path)
    all_features = meta["all_features"]

    # ── Load recent labeled production data from inference_logs ─────────
    from api.db import SessionLocal, InferenceLog
    from datetime import datetime, timedelta
    import json as _json

    production_rows = []
    db = SessionLocal()
    try:
        # Get labeled logs from the last 30 days
        cutoff = datetime.utcnow() - timedelta(hours=720)
        labeled_logs = db.query(InferenceLog).filter(
            InferenceLog.timestamp >= cutoff,
            InferenceLog.label_actual.isnot(None),
        ).all()

        for log in labeled_logs:
            row = _json.loads(log.features)
            row["target"] = log.label_actual
            production_rows.append(row)
    finally:
        db.close()

    if len(production_rows) >= 50:
        df_prod = pd.DataFrame(production_rows)
        # Blend: 70% production data + 30% reference data (cap reference for balance)
        ref_sample = df_ref.sample(
            n=min(len(df_prod) * 3 // 10, len(df_ref)),
            random_state=config.RANDOM_SEED
        )
        df = pd.concat([df_prod, ref_sample], ignore_index=True)
        print(f"[retrain] Training on blended data: {len(df_prod)} production rows + {len(ref_sample)} reference rows")
    else:
        df = df_ref
        print(f"[retrain] Insufficient production data ({len(production_rows)} rows). Using reference data only.")

    X = df[all_features]
    y = df["target"]

    # Split with a different random seed to get a fresh evaluation set
    retrain_seed = config.RANDOM_SEED + np.random.randint(1, 1000)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=retrain_seed, stratify=y
    )

    # ── Champion: current Production model ──────────────────────────────
    print("[retrain] Loading champion (current Production model)...")
    try:
        champion_model = mlflow.sklearn.load_model(
            f"models:/{config.REGISTERED_MODEL_NAME}@Production"
        )
        champion_pred = champion_model.predict(X_test)
        champion_f1 = f1_score(y_test, champion_pred, average="binary", zero_division=0)
        print(f"[retrain] Champion F1: {champion_f1:.4f}")
    except Exception as e:
        print(f"[retrain] WARNING: Could not load champion: {e}")
        champion_f1 = 0.0

    # ── Challenger: freshly trained model ───────────────────────────────
    print("[retrain] Training challenger model...")
    preprocessor = build_preprocessor(X_train)

    # Slightly different hyperparameters to explore
    challenger_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=150,         # more trees
            max_depth=20,             # deeper
            min_samples_split=5,
            random_state=retrain_seed,
            n_jobs=-1,
        )),
    ])

    mlflow.set_experiment("adult_income_retrain")

    with mlflow.start_run(run_name=f"retrain_challenger") as run:
        challenger_pipeline.fit(X_train, y_train)
        challenger_pred = challenger_pipeline.predict(X_test)
        challenger_f1 = f1_score(y_test, challenger_pred, average="binary", zero_division=0)
        challenger_acc = accuracy_score(y_test, challenger_pred)

        print(f"[retrain] Challenger F1: {challenger_f1:.4f}")

        # Log to MLflow
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", 150)
        mlflow.log_param("max_depth", 20)
        mlflow.log_param("retrain_seed", retrain_seed)
        mlflow.log_param("production_rows_used", len(production_rows))
        mlflow.log_metric("f1_score", challenger_f1)
        mlflow.log_metric("accuracy", challenger_acc)
        mlflow.log_metric("champion_f1", champion_f1)

        # Register the model
        mlflow.sklearn.log_model(
            challenger_pipeline,
            artifact_path="model",
            registered_model_name=config.REGISTERED_MODEL_NAME,
        )

    # ── Champion vs Challenger ──────────────────────────────────────────
    result = {
        "champion_f1": champion_f1,
        "challenger_f1": challenger_f1,
        "promoted": False,
    }

    if challenger_f1 >= champion_f1:
        print(f"[retrain] Challenger ({challenger_f1:.4f}) >= Champion ({champion_f1:.4f})")
        print("[retrain] Promoting challenger to Production...")

        # Get latest version and promote
        client = mlflow.MlflowClient()
        versions = client.search_model_versions(
            f"name='{config.REGISTERED_MODEL_NAME}'"
        )
        latest = max(versions, key=lambda v: int(v.version))

        client.set_registered_model_alias(
            name=config.REGISTERED_MODEL_NAME,
            alias="Production",
            version=latest.version,
        )

        # Update feature metadata with new baseline F1
        meta["baseline_f1"] = challenger_f1
        meta["baseline_accuracy"] = challenger_acc
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        result["promoted"] = True
        result["new_version"] = latest.version
        print(f"[retrain] New Production model: version {latest.version}")
    else:
        print(f"[retrain] Challenger ({challenger_f1:.4f}) < Champion ({champion_f1:.4f})")
        print("[retrain] Keeping current Production model (no promotion).")

    return result


# ── CLI entry point ─────────────────────────────────────────────────────

if __name__ == "__main__":
    result = run_retrain()
    print(f"\nRetrain result: {json.dumps(result, indent=2, default=str)}")
