"""
FastAPI application for ML inference.

Endpoints:
  GET  /health    — liveness check + current model version
  POST /predict   — run inference, log request to SQLite
  POST /feedback  — backfill ground-truth label for a previous prediction

All prediction requests are stored in inference_logs for downstream
drift detection and performance monitoring.
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import uuid
import json
from datetime import datetime
from typing import Optional

import pandas as pd
from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

import config
from api.db import get_db, SessionLocal, InferenceLog
from api.model_loader import load_production_model, get_model, get_model_version, get_feature_metadata


# ── Pydantic schemas ─────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """Input features as a flat dictionary. Keys must match training feature names."""
    features: dict

class PredictResponse(BaseModel):
    request_id: str
    predicted_class: int
    prediction_probability: float
    model_version: str

class FeedbackRequest(BaseModel):
    """Backfill actual label for a previous prediction."""
    request_id: str
    label_actual: int

class FeedbackResponse(BaseModel):
    status: str
    request_id: str

class HealthResponse(BaseModel):
    status: str
    model_version: str
    timestamp: str


# ── App ──────────────────────────────────────────────────────────────────

app = FastAPI(
    title="ML Monitoring - Inference API",
    description="Serves predictions from the Production model and logs all requests.",
    version="1.0.0",
)


@app.on_event("startup")
def startup_event():
    """Load the Production model from MLflow registry on startup."""
    print("[api] Loading production model...")
    load_production_model()
    print(f"[api] Model version {get_model_version()} loaded and ready.")


# ── Endpoints ────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    """Liveness check with current model version."""
    return HealthResponse(
        status="healthy",
        model_version=get_model_version(),
        timestamp=datetime.utcnow().isoformat(),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest, db: Session = Depends(get_db)):
    """
    Run inference on the provided features.
    Logs the request + prediction to inference_logs for monitoring.
    """
    model = get_model()
    meta = get_feature_metadata()
    request_id = str(uuid.uuid4())

    # Build DataFrame from input features — column order must match training
    all_features = meta.get("all_features", list(request.features.keys()))
    try:
        input_df = pd.DataFrame([request.features])[all_features]
    except KeyError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Missing feature(s): {e}. Expected: {all_features}",
        )

    # Cast categorical columns to match training dtype
    cat_features = meta.get("cat_features", [])
    for col in cat_features:
        if col in input_df.columns:
            input_df[col] = input_df[col].astype(str)

    # Predict
    try:
        proba = model.predict_proba(input_df)[0]
        predicted_class = int(proba.argmax())
        prediction_prob = float(proba[1])  # probability of positive class (>50K)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    # Log to database
    log_entry = InferenceLog(
        request_id=request_id,
        prediction=prediction_prob,
        predicted_class=predicted_class,
        model_version=get_model_version(),
    )
    log_entry.set_features(request.features)
    db.add(log_entry)
    db.commit()

    return PredictResponse(
        request_id=request_id,
        predicted_class=predicted_class,
        prediction_probability=prediction_prob,
        model_version=get_model_version(),
    )


@app.post("/feedback", response_model=FeedbackResponse)
def feedback(request: FeedbackRequest, db: Session = Depends(get_db)):
    """
    Backfill the actual label for a previous prediction.
    This enables performance tracking (comparing prediction vs reality).
    """
    log_entry = db.query(InferenceLog).filter(
        InferenceLog.request_id == request.request_id
    ).first()

    if not log_entry:
        raise HTTPException(
            status_code=404,
            detail=f"No prediction found for request_id={request.request_id}",
        )

    log_entry.label_actual = request.label_actual
    db.commit()

    return FeedbackResponse(
        status="label_recorded",
        request_id=request.request_id,
    )
