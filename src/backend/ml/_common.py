"""Helpers shared by the scripts: makes ``app`` importable and loads data splits."""
from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT = BACKEND_DIR.parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import pandas as pd  # noqa: E402

from app.core.config import PROCESSED_DIR  # noqa: E402


def load_split(name: str) -> pd.DataFrame:
    """Load a data split from ``data/processed``.

    Args:
        name: Split name: ``train``, ``val`` or ``test``.

    Returns:
        The split as a DataFrame.
    """
    return pd.read_csv(PROCESSED_DIR / f"{name}.csv")
