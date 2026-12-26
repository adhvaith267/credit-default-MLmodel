"""Load and split the Give Me Some Credit training data."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from config import CONFIG

logger = logging.getLogger(__name__)


def load_data(data_path: str | Path) -> pd.DataFrame:
    """Load a training CSV from a file or a directory containing one CSV."""
    path = Path(data_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Data file '{path}' not found. Download cs-training.csv from "
            "the Kaggle 'Give Me Some Credit' competition and place it there."
        )

    if path.is_dir():
        csv_files = sorted(path.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in: {path}")
        if len(csv_files) > 1:
            logger.warning("Multiple CSVs found; using: %s", csv_files[0])
        path = csv_files[0]

    logger.info("Loading data from: %s", path)
    data = pd.read_csv(path)
    logger.info("Loaded %d rows × %d columns", *data.shape)
    return data


def make_splits(
    data: pd.DataFrame,
    val_size: float,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified train, validation and test splits."""
    if val_size <= 0 or test_size <= 0 or val_size + test_size >= 1:
        raise ValueError("val_size and test_size must be positive and sum to less than 1.")

    target = CONFIG.target_column
    if target not in data.columns:
        raise ValueError(f"Target column '{target}' is missing from the dataset.")

    train_val, test = train_test_split(
        data,
        test_size=test_size,
        stratify=data[target],
        random_state=random_state,
    )

    val_fraction_of_remaining = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=val_fraction_of_remaining,
        stratify=train_val[target],
        random_state=random_state,
    )

    logger.info(
        "Split sizes — train: %d  val: %d  test: %d",
        len(train),
        len(val),
        len(test),
    )
    return train, val, test
