"""
Restore Production Alias Script.

If no model has the 'Production' alias (e.g., after multiple retraining tests
cause the alias to be lost), this script finds the best-performing registered
model version by F1 score and sets it as Production.

Usage:
    python scripts/restore_production_alias.py
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import mlflow
import config


def restore_production_alias() -> None:
    mlflow.set_tracking_uri(config.MLFLOW_BACKEND_URI)
    client = mlflow.MlflowClient()

    # Check if Production alias already exists
    try:
        existing = client.get_model_version_by_alias(
            name=config.REGISTERED_MODEL_NAME,
            alias="Production",
        )
        print(f"[restore] Production alias already set to version {existing.version}. No action needed.")
        return
    except Exception:
        print("[restore] No Production alias found. Searching for best version...")

    # Get all versions and find the one with the highest F1 score
    versions = client.search_model_versions(f"name='{config.REGISTERED_MODEL_NAME}'")
    if not versions:
        print("[restore] ERROR: No registered model versions found. Run 'python training/train_baseline.py' first.")
        return

    best_version = None
    best_f1 = -1.0

    for v in versions:
        try:
            run = client.get_run(v.run_id)
            f1 = run.data.metrics.get("f1_score", -1.0)
            if f1 > best_f1:
                best_f1 = f1
                best_version = v
        except Exception:
            continue

    if best_version is None:
        # Fallback: use the latest version
        best_version = max(versions, key=lambda v: int(v.version))
        print(f"[restore] No F1 metrics found. Falling back to latest version: {best_version.version}")
    else:
        print(f"[restore] Best version found: v{best_version.version} with F1={best_f1:.4f}")

    # Assign Production alias
    client.set_registered_model_alias(
        name=config.REGISTERED_MODEL_NAME,
        alias="Production",
        version=best_version.version,
    )
    print(f"[restore] SUCCESS: Version {best_version.version} is now tagged as 'Production'.")
    print(f"[restore] Restart the API server for changes to take effect.")


if __name__ == "__main__":
    restore_production_alias()
