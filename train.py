"""Command-line entry point for local GMSC model training.

Usage:
    uv run python train.py \
        --data-path data/cs-training.csv \
        --model-dir artifacts \
        --model all --tune --tune-trials 50
"""

from __future__ import annotations

import argparse
import logging
import sys

from config import CONFIG
from training.pipeline import TrainingConfig, train_and_evaluate


def _str_to_bool(value: str | bool) -> bool:
    """Parse optional boolean command-line values."""
    if isinstance(value, bool):
        return value
    normalized = value.lower()
    if normalized in ("true", "1", "yes"):
        return True
    if normalized in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def parse_args() -> argparse.Namespace:
    """Parse training command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train the GMSC probability-of-default model."
    )
    parser.add_argument(
        "--data-path",
        default=str(CONFIG.data_path),
        help="Training CSV or a directory containing it.",
    )
    parser.add_argument(
        "--model-dir",
        default=str(CONFIG.artifacts_dir),
        help="Directory where trained artifacts will be saved.",
    )
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument(
        "--model",
        default="all",
        choices=["xgboost", "lightgbm", "logistic", "all"],
        help="Candidate model(s) to train and compare.",
    )
    parser.add_argument(
        "--tune",
        nargs="?",
        const=True,
        default=False,
        type=_str_to_bool,
        help="Tune XGBoost and LightGBM with Optuna.",
    )
    parser.add_argument(
        "--tune-trials",
        type=int,
        default=50,
        help="Optuna trials per tree model (default: 50).",
    )
    parser.add_argument(
        "--calibration-method",
        default="isotonic",
        choices=["isotonic", "platt"],
    )
    parser.add_argument("--random-state", type=int, default=CONFIG.random_state)
    return parser.parse_args()


def main() -> None:
    """Run training using command-line options."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(message)s",
        stream=sys.stdout,
    )
    args = parse_args()
    train_and_evaluate(
        TrainingConfig(
            data_path=args.data_path,
            model_dir=args.model_dir,
            val_size=args.val_size,
            test_size=args.test_size,
            model=args.model,
            tune=args.tune,
            tune_trials=args.tune_trials,
            calibration_method=args.calibration_method,
            random_state=args.random_state,
        )
    )


if __name__ == "__main__":
    main()
