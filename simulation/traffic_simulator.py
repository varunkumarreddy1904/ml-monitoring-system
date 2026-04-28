"""
Traffic simulator: sends prediction requests to the FastAPI inference API.

Modes:
  --drift       Injects covariate shift (numerical offsets, categorical flips)
  --requests N  Number of requests to send (default: 500)
  --feedback    Also sends ground-truth labels via /feedback (simulated)

The simulator samples rows from the training reference set, optionally
mutates them to introduce drift, and posts to /predict. If --feedback
is set, it also calls /feedback with the original label (for performance
tracking).

Usage:
    python simulation/traffic_simulator.py --requests 500
    python simulation/traffic_simulator.py --requests 500 --drift
    python simulation/traffic_simulator.py --requests 500 --drift --feedback
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import argparse
import json
import time
import random
import requests
import pandas as pd
import numpy as np

import config


API_URL = f"http://{config.API_HOST}:{config.API_PORT}"


def load_reference_data() -> pd.DataFrame:
    """Load the reference dataset saved during training."""
    ref_path = config.REFERENCE_DIR / "reference_data.csv"
    if not ref_path.exists():
        print(f"[simulator] ERROR: Reference data not found at {ref_path}")
        print("[simulator] Run 'make train' first.")
        sys.exit(1)
    df = pd.read_csv(ref_path)
    print(f"[simulator] Loaded {len(df)} reference rows from {ref_path}")
    return df


def inject_drift(row: dict, meta: dict) -> dict:
    """
    Mutate a feature dict to simulate covariate shift.

    Numerical drift: shift values to simulate population change.
    Categorical drift: flip distributions to unlikely values.
    """
    drifted = row.copy()
    num_features = meta.get("num_features", [])
    cat_features = meta.get("cat_features", [])

    # Numerical drift: apply offsets that push values out of training distribution
    drift_offsets = {
        "age": 15,                # older population
        "fnlwgt": 50000,          # shift in sampling weight
        "education-num": 3,       # higher education level
        "capital-gain": 5000,     # more capital gains
        "capital-loss": 500,      # more capital losses
        "hours-per-week": 15,     # longer work hours
    }
    for feat, offset in drift_offsets.items():
        if feat in drifted and feat in num_features:
            try:
                drifted[feat] = float(drifted[feat]) + offset + random.gauss(0, offset * 0.2)
            except (ValueError, TypeError):
                pass

    # Categorical drift: flip to less common categories
    cat_flips = {
        "workclass": "Self-emp-inc",
        "education": "Doctorate",
        "marital-status": "Married-AF-spouse",
        "occupation": "Armed-Forces",
        "relationship": "Other-relative",
        "race": "Other",
        "native-country": "Honduras",
    }
    for feat, new_val in cat_flips.items():
        if feat in drifted and feat in cat_features:
            # Flip with 70% probability to create clear but not uniform drift
            if random.random() < 0.7:
                drifted[feat] = new_val

    return drifted


def send_requests(
    df: pd.DataFrame,
    n_requests: int,
    drift: bool,
    send_feedback: bool,
    meta: dict,
) -> None:
    """Sample rows, optionally drift them, and send to the API."""
    # Sample with replacement
    indices = np.random.choice(len(df), size=n_requests, replace=True)
    success = 0
    errors = 0
    feedback_sent = 0

    print(f"[simulator] Sending {n_requests} requests (drift={drift}, feedback={send_feedback})...")
    start = time.time()

    for i, idx in enumerate(indices):
        row = df.iloc[idx]
        # Separate target from features
        actual_label = int(row.get("target", 0))
        features = row.drop("target", errors="ignore").to_dict()

        # Convert numpy types to native Python types for JSON serialization
        features = {k: _to_python(v) for k, v in features.items()}

        if drift:
            features = inject_drift(features, meta)

        try:
            resp = requests.post(
                f"{API_URL}/predict",
                json={"features": features},
                timeout=10,
            )
            if resp.status_code == 200:
                success += 1
                result = resp.json()

                # Optionally send feedback with the original label
                if send_feedback:
                    fb_resp = requests.post(
                        f"{API_URL}/feedback",
                        json={
                            "request_id": result["request_id"],
                            "label_actual": actual_label,
                        },
                        timeout=10,
                    )
                    if fb_resp.status_code == 200:
                        feedback_sent += 1
            else:
                errors += 1
                if errors <= 3:
                    print(f"  [error] Request {i}: {resp.status_code} {resp.text[:200]}")
        except requests.exceptions.ConnectionError:
            errors += 1
            if errors == 1:
                print(f"  [error] Cannot connect to {API_URL}. Is the API running? (make run-api)")
            if errors >= 5:
                print(f"  [error] Too many connection errors ({errors}). Aborting.")
                break
        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f"  [error] Request {i}: {e}")

        # Progress indicator every 100 requests
        if (i + 1) % 100 == 0:
            print(f"  ... {i + 1}/{n_requests} sent")

    elapsed = time.time() - start
    print(f"[simulator] Complete: {success} OK, {errors} errors in {elapsed:.1f}s")
    if send_feedback:
        print(f"[simulator] Feedback sent: {feedback_sent}")

    # Save incoming data snapshot for drift detection reference
    if drift:
        incoming_path = config.INCOMING_DIR / "drifted_batch.csv"
    else:
        incoming_path = config.INCOMING_DIR / "normal_batch.csv"
    sample_df = df.iloc[indices[:min(100, len(indices))]].copy()
    config.INCOMING_DIR.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(incoming_path, index=False)
    print(f"[simulator] Sample saved to {incoming_path}")


def _to_python(val):
    """Convert numpy/pandas types to native Python for JSON serialization."""
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, np.ndarray):
        return val.tolist()
    if pd.isna(val):
        return None
    return val


def main():
    parser = argparse.ArgumentParser(description="ML Monitoring Traffic Simulator")
    parser.add_argument("--requests", type=int, default=500, help="Number of requests to send")
    parser.add_argument("--drift", action="store_true", help="Inject covariate shift")
    parser.add_argument("--feedback", action="store_true", default=True,
                        help="Also send ground-truth labels (default: True)")
    parser.add_argument("--no-feedback", action="store_false", dest="feedback",
                        help="Skip sending feedback labels")
    args = parser.parse_args()

    # Load reference data and metadata
    df = load_reference_data()
    meta_path = config.REFERENCE_DIR / "feature_metadata.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
    else:
        meta = {}

    send_requests(df, args.requests, args.drift, args.feedback, meta)


if __name__ == "__main__":
    main()
