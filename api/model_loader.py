"""
Model loader: pulls the Production-aliased model from MLflow registry.

Loads the model once on startup and provides a reload function for when
a new model gets promoted via retraining.
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import json
import mlflow
import mlflow.sklearn
import config


# Module-level state
_model = None
_model_version = None
_feature_metadata = None


def load_production_model() -> None:
    """
    Load the model with the 'Production' alias from the MLflow registry.
    Uses the local SQLite backend directly (no MLflow server required).
    """
    global _model, _model_version, _feature_metadata

    mlflow.set_tracking_uri(config.MLFLOW_BACKEND_URI)
    client = mlflow.MlflowClient()

    # Get version tagged with Production alias
    try:
        version_info = client.get_model_version_by_alias(
            name=config.REGISTERED_MODEL_NAME,
            alias="Production",
        )
        _model_version = version_info.version
        model_uri = f"models:/{config.REGISTERED_MODEL_NAME}@Production"
        print(f"[model_loader] Loading model version {_model_version} from {model_uri}")
        _model = mlflow.sklearn.load_model(model_uri)
    except Exception as e:
        print(f"[model_loader] ERROR loading Production model: {e}")
        raise

    # Load feature metadata
    meta_path = config.REFERENCE_DIR / "feature_metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            _feature_metadata = json.load(f)
        print(f"[model_loader] Feature metadata loaded: {list(_feature_metadata.keys())}")
    else:
        print(f"[model_loader] WARNING: {meta_path} not found, metadata unavailable")
        _feature_metadata = {}


def get_model():
    """Return the loaded sklearn pipeline. Raises if not yet loaded."""
    if _model is None:
        raise RuntimeError("Model not loaded. Call load_production_model() first.")
    return _model


def get_model_version() -> str:
    """Return the current Production model version string."""
    return str(_model_version) if _model_version else "unknown"


def get_feature_metadata() -> dict:
    """Return feature metadata (num/cat feature lists, baseline metrics)."""
    return _feature_metadata or {}
