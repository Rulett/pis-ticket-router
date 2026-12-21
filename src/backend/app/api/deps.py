"""Objects shared by request handlers and helpers to access them."""
from __future__ import annotations

import json

from fastapi import HTTPException

from app.core.config import ServiceSettings
from app.services.predictor import BasePredictor
from app.services.routing import Router


class AppState:
    """Objects created at startup and shared by request handlers.

    Attributes:
        predictor: Loaded model, or None if loading failed.
        router: Category-to-queue router.
        settings: Service settings read from the environment.
    """

    predictor: BasePredictor | None = None
    router: Router | None = None
    settings: ServiceSettings | None = None


state = AppState()


def require_model() -> BasePredictor:
    """Return the loaded model.

    Returns:
        The predictor created at startup.

    Raises:
        HTTPException: 503 if the model is not loaded.
    """
    if state.predictor is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    return state.predictor


def write_request_log(record: dict) -> None:
    """Append a request record to the JSON Lines log.

    The log keeps the ticket text, the model answer and the latency so that
    wrong routes can be analysed later.

    Args:
        record: JSON-serializable record.
    """
    path = state.settings.log_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
