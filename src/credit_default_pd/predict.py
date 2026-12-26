"""
predict.py — Load a trained GMSC PD model and score borrowers.

Python usage:
    from credit_default_pd.predict import load_artifacts, predict
    artifacts = load_artifacts("artifacts")
    results = predict(borrowers, artifacts)   # dict or list of dicts

CLI usage:
    uv run python -m credit_default_pd.predict \
        --model-dir artifacts --input borrowers.json [--explain]

Each borrower needs the 10 raw GMSC columns (see RAW_INPUT_COLUMNS).
Each result looks like:
    {"pd": 0.083, "status": "APPROVED", "model_version": "gmsc-v1",
     "risk_drivers": []}
Risk drivers (SHAP) are computed for DECLINED borrowers (PD >= RISK_THRESHOLD)
or when explain=True.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from credit_default_pd.calibration import calibrate_probabilities
from credit_default_pd.config import CONFIG
from credit_default_pd.explain import get_risk_drivers

logger = logging.getLogger(__name__)

# Version tag embedded in every response so the backend can track
# which model version produced each PD.
MODEL_VERSION = os.environ.get("MODEL_VERSION", "gmsc-v1")
RISK_THRESHOLD = float(os.environ.get("RISK_THRESHOLD", "0.10"))

# Expected raw input columns (before feature engineering).
RAW_INPUT_COLUMNS = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]


# ---------------------------------------------------------------------------
# Loading, validation, prediction
# ---------------------------------------------------------------------------

def load_artifacts(model_dir: str | Path = CONFIG.artifacts_dir) -> dict:
    """Load model, preprocessor and calibrator saved by train.py."""
    model_dir = Path(model_dir)
    logger.info("Loading artifacts from: %s", model_dir)
    return {
        "model": joblib.load(model_dir / "model.joblib"),
        "preprocessor": joblib.load(model_dir / "preprocessor.joblib"),
        "calibrator": joblib.load(model_dir / "calibrator.joblib"),
    }


def to_dataframe(borrowers: dict | list[dict]) -> pd.DataFrame:
    """Convert one borrower dict or a list of dicts to a validated DataFrame."""
    if isinstance(borrowers, dict):
        borrowers = [borrowers]
    df = pd.DataFrame(borrowers)
    missing = [c for c in RAW_INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")
    return df


def predict(
    borrowers: dict | list[dict] | pd.DataFrame,
    artifacts: dict,
    explain: bool = False,
) -> list[dict]:
    """
    Score borrowers: preprocess -> model -> calibrate -> (optional) SHAP drivers.

    Returns one result dict per borrower.
    """
    df = borrowers if isinstance(borrowers, pd.DataFrame) else to_dataframe(borrowers)
    missing = [c for c in RAW_INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    model = artifacts["model"]
    X = artifacts["preprocessor"].transform(df)
    raw_probs = model.predict_proba(X)[:, 1]
    probs = np.clip(calibrate_probabilities(artifacts["calibrator"], raw_probs), 0.0, 1.0)

    results = []
    for i, p in enumerate(probs):
        pd_val = float(p)
        declined = pd_val >= RISK_THRESHOLD
        drivers = []
        if declined or explain:
            try:
                drivers = get_risk_drivers(model, X[i], top_n=3)
            except Exception as e:  # e.g. non-tree model (logistic)
                logger.warning("Could not generate SHAP risk drivers: %s", e)
        results.append({
            "pd": round(pd_val, 6),
            "status": "DECLINED" if declined else "APPROVED",
            "model_version": MODEL_VERSION,
            "risk_drivers": drivers,
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Score borrowers with the trained PD model.")
    parser.add_argument("--model-dir", default=str(CONFIG.artifacts_dir))
    parser.add_argument("--input", required=True, help="JSON file: one borrower or a list.")
    parser.add_argument("--explain", action="store_true", help="Always return SHAP risk drivers.")
    args = parser.parse_args()

    with open(args.input) as f:
        borrowers = json.load(f)
    results = predict(borrowers, load_artifacts(args.model_dir), explain=args.explain)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
