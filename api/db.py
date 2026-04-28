"""
SQLAlchemy ORM models and engine setup for the monitoring database.

Two tables:
  - inference_logs: every prediction request + optional ground-truth label
  - monitoring_metrics: drift / performance metrics written by monitoring jobs

The engine uses check_same_thread=False so FastAPI's threaded requests
can share a single SQLite connection pool safely.
"""

import json
from datetime import datetime
from typing import Optional

from sqlalchemy import create_engine, Column, Integer, Text, DateTime, Float
from sqlalchemy.orm import declarative_base, sessionmaker, Session

import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# ── Engine & Session ─────────────────────────────────────────────────────
engine = create_engine(
    config.MONITORING_DB_URL,
    connect_args={"check_same_thread": False},  # required for SQLite + FastAPI
    echo=False,
)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

Base = declarative_base()


def get_db() -> Session:
    """FastAPI dependency: yields a DB session and closes it after the request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── ORM Models ───────────────────────────────────────────────────────────

class InferenceLog(Base):
    """Records every prediction request that flows through the /predict endpoint."""
    __tablename__ = "inference_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    request_id = Column(Text, nullable=False)         # UUID string
    features = Column(Text, nullable=False)            # JSON-serialized dict
    prediction = Column(Float, nullable=False)         # raw probability
    predicted_class = Column(Integer, nullable=False)  # 0 or 1
    label_actual = Column(Integer, nullable=True)      # backfilled via /feedback
    model_version = Column(Text, nullable=False)

    def set_features(self, features_dict: dict) -> None:
        """Serialize a feature dict to JSON text for storage."""
        self.features = json.dumps(features_dict)

    def get_features(self) -> dict:
        """Deserialize stored JSON text back to a dict."""
        return json.loads(self.features)


class MonitoringMetric(Base):
    """Stores drift and performance metrics computed by monitoring jobs."""
    __tablename__ = "monitoring_metrics"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    metric_name = Column(Text, nullable=False)    # e.g. 'psi', 'ks_pvalue', 'f1'
    feature_name = Column(Text, nullable=True)    # NULL for model-level metrics
    value = Column(Float, nullable=False)
    status = Column(Text, nullable=False)         # 'ok', 'warning', 'critical'
    model_version = Column(Text, nullable=False)
