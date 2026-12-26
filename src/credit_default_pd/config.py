"""Central configuration for the GMSC probability-of-default project."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    # Default local paths (relative to the project root)
    data_path: Path = PROJECT_ROOT / "data" / "cs-training.csv"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"

    # Training
    random_state: int = 42
    target_column: str = "SeriousDlqin2yrs"


CONFIG = Config()
