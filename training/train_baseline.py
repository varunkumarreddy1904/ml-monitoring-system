"""
Train baseline model on UCI Adult Income dataset.

Workflow:
  1. Fetch the dataset via sklearn's fetch_openml
  2. Preprocess (encode categoricals, impute missing)
  3. Train a RandomForest classifier
  4. Log params, metrics, and model to MLflow
  5. Register the model and promote to "Production" alias
  6. Save reference data snapshot for drift detection

Usage:
    python training/train_baseline.py
"""

import sys
from pathlib import Path

# Ensure project root is importable
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import json
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score, accuracy_score, classification_report

import mlflow
import mlflow.sklearn

import config


def load_adult_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """
    Fetch the Adult Income dataset from OpenML.
    Returns feature DataFrame and binary target Series (0 = <=50K, 1 = >50K).
    """
    print("[train] Fetching Adult Income dataset from OpenML...")
    data = fetch_openml("adult", version=2, as_frame=True, parser="auto")
    X = data.data
    y = data.target

    # Encode target: <=50K → 0, >50K → 1
    le = LabelEncoder()
    y_encoded = pd.Series(le.fit_transform(y), name="income", index=y.index)
    print(f"[train] Dataset shape: {X.shape}, target classes: {le.classes_}")
    return X, y_encoded


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """
    Build a ColumnTransformer that:
      - Imputes + passes through numerical features
      - Imputes + ordinal-encodes categorical features

    Using OrdinalEncoder (not OneHot) to keep feature count manageable
    for drift detection — each original feature maps to exactly one column.
    """
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["category", "object"]).columns.tolist()

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
    )
    return preprocessor


def train_and_log(X: pd.DataFrame, y: pd.Series) -> None:
    """Train a RandomForest, log everything to MLflow, register as Production."""
    # Track which columns are numerical vs categorical (for drift detection later)
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["category", "object"]).columns.tolist()
    all_feature_names = num_cols + cat_cols

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=y
    )

    # Build full pipeline
    preprocessor = build_preprocessor(X_train)
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            random_state=config.RANDOM_SEED,
            n_jobs=-1,
        )),
    ])

    # Configure MLflow — use local backend directly (no server needed for training)
    mlflow.set_tracking_uri(config.MLFLOW_BACKEND_URI)
    mlflow.set_experiment("adult_income_baseline")

    with mlflow.start_run(run_name="baseline_v1") as run:
        print(f"[train] MLflow run ID: {run.info.run_id}")

        # Train
        print("[train] Training RandomForest...")
        model.fit(X_train, y_train)

        # Evaluate
        y_pred = model.predict(X_test)
        f1 = f1_score(y_test, y_pred, average="binary")
        accuracy = accuracy_score(y_test, y_pred)

        print(f"[train] F1 Score:  {f1:.4f}")
        print(f"[train] Accuracy:  {accuracy:.4f}")
        print(classification_report(y_test, y_pred))

        # Log parameters
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("max_depth", 15)
        mlflow.log_param("test_size", config.TEST_SIZE)
        mlflow.log_param("random_seed", config.RANDOM_SEED)
        mlflow.log_param("num_features", json.dumps(num_cols))
        mlflow.log_param("cat_features", json.dumps(cat_cols))
        mlflow.log_param("all_feature_names", json.dumps(all_feature_names))

        # Log metrics
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric(config.BASELINE_F1_KEY, f1)

        # Log model
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name=config.REGISTERED_MODEL_NAME,
        )

        # Save reference dataset for drift detection
        # Use the training set as the reference distribution
        reference_df = X_train.copy()
        reference_df["target"] = y_train.values
        ref_path = config.REFERENCE_DIR / "reference_data.csv"
        config.REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
        reference_df.to_csv(ref_path, index=False)
        print(f"[train] Reference data saved to {ref_path} ({len(reference_df)} rows)")

        # Also log reference data as artifact
        mlflow.log_artifact(str(ref_path), artifact_path="reference")

        # Save feature metadata for the API and drift engine
        feature_meta = {
            "num_features": num_cols,
            "cat_features": cat_cols,
            "all_features": all_feature_names,
            "baseline_f1": f1,
            "baseline_accuracy": accuracy,
        }
        meta_path = config.REFERENCE_DIR / "feature_metadata.json"
        with open(meta_path, "w") as f:
            json.dump(feature_meta, f, indent=2)
        mlflow.log_artifact(str(meta_path), artifact_path="reference")
        print(f"[train] Feature metadata saved to {meta_path}")

    # Promote to Production alias
    _promote_to_production(run.info.run_id)
    print("[train] Done. Baseline model registered and promoted to Production.")


def _promote_to_production(run_id: str) -> None:
    """
    Set the 'Production' alias on the latest version of the registered model.
    MLflow >= 2.9 uses aliases instead of the deprecated Stage-based transitions.
    """
    client = mlflow.MlflowClient()
    # Get the latest version number
    versions = client.search_model_versions(
        f"name='{config.REGISTERED_MODEL_NAME}'"
    )
    if not versions:
        print("[train] WARNING: No model versions found to promote.")
        return

    latest = max(versions, key=lambda v: int(v.version))
    print(f"[train] Setting 'Production' alias on version {latest.version}")
    client.set_registered_model_alias(
        name=config.REGISTERED_MODEL_NAME,
        alias="Production",
        version=latest.version,
    )


if __name__ == "__main__":
    X, y = load_adult_dataset()
    train_and_log(X, y)
