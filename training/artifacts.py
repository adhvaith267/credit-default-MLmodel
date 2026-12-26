"""Persistence helpers for trained model artifacts and metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib


def save_artifacts(
    model_dir: str | Path,
    model: Any,
    preprocessor: Any,
    calibrator: Any,
    metrics: dict,
) -> None:
    """Save the selected model, preprocessing pipeline, calibrator and metrics."""
    output_dir = Path(model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, output_dir / "model.joblib")
    joblib.dump(preprocessor, output_dir / "preprocessor.joblib")
    joblib.dump(calibrator, output_dir / "calibrator.joblib")

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
