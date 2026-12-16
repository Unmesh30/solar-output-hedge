"""Repository paths and YAML configuration loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"


def load_config(name: str = "data.yaml") -> dict[str, Any]:
    """Load a YAML file from ``configs/``."""
    with open(CONFIG_DIR / name) as f:
        return yaml.safe_load(f)
