"""Artifact paths and service settings overridable through environment variables."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
CHALLENGE_PATH = DATA_DIR / "challenge" / "challenge_set.csv"
LABEL_MAPPING_PATH = PROCESSED_DIR / "label_mapping.json"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
ROUTING_CONFIG_PATH = BACKEND_DIR / "configs" / "routing.json"


def load_label_mapping(path: Path = LABEL_MAPPING_PATH) -> tuple[dict[str, int], dict[int, str]]:
    """Load the shared label dictionary produced by the data preparation step.

    Args:
        path: Path to ``label_mapping.json`` with ``label2id`` and ``id2label`` keys.

    Returns:
        A pair ``(label2id, id2label)`` with integer class ids.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    label2id = {k: int(v) for k, v in raw["label2id"].items()}
    id2label = {int(k): v for k, v in raw["id2label"].items()}
    return label2id, id2label


@dataclass(frozen=True)
class ServiceSettings:
    """Settings of the inference REST service.

    Every field is read from an environment variable when the object is created,
    so the same image can serve different models without rebuilding.

    Attributes:
        backend: Model backend, ``"transformer"`` or ``"tfidf"`` (``MODEL_BACKEND``).
        model_dir: Directory with the trained model (``MODEL_DIR``).
        routing_config: Path to the routing rules JSON (``ROUTING_CONFIG``).
        max_length: Maximum tokenized sequence length (``MAX_LENGTH``).
        max_batch_size: Maximum number of tickets in a batch request (``MAX_BATCH_SIZE``).
        database_url: SQLAlchemy URL of the prediction database (``DATABASE_URL``);
            if empty, predictions and feedback are written to JSON Lines files.
        log_dir: Directory of the JSON Lines files (``LOG_DIR``).
    """

    backend: str = field(default_factory=lambda: os.getenv("MODEL_BACKEND", "transformer"))
    model_dir: Path = field(
        default_factory=lambda: Path(os.getenv("MODEL_DIR", str(MODELS_DIR / "mbert")))
    )
    routing_config: Path = field(
        default_factory=lambda: Path(os.getenv("ROUTING_CONFIG", str(ROUTING_CONFIG_PATH)))
    )
    max_length: int = field(default_factory=lambda: int(os.getenv("MAX_LENGTH", "256")))
    max_batch_size: int = field(default_factory=lambda: int(os.getenv("MAX_BATCH_SIZE", "32")))
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", ""))
    log_dir: Path = field(default_factory=lambda: Path(os.getenv("LOG_DIR", "logs")))
