"""Objects shared by request handlers and helpers to access them."""
from __future__ import annotations

import logging

from fastapi import HTTPException

from app.core.config import ServiceSettings
from app.db.storage import PredictionRecord, PredictionStore
from app.services.predictor import BasePredictor
from app.services.routing import Router

logger = logging.getLogger("ticket_router.api")


class AppState:
    """Objects created at startup and shared by request handlers.

    Attributes:
        predictor: Loaded model, or None if loading failed.
        router: Category-to-queue router.
        settings: Service settings read from the environment.
        store: Storage of predictions and operator feedback.
    """

    predictor: BasePredictor | None = None
    router: Router | None = None
    settings: ServiceSettings | None = None
    store: PredictionStore | None = None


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


def save_predictions(records: list[PredictionRecord]) -> None:
    """Save classified tickets without failing the request.

    The answer has already been computed, so a storage error is only logged.

    Args:
        records: Records to save.
    """
    try:
        state.store.save_predictions(records)
    except Exception:
        logger.exception("Не удалось сохранить результаты классификации")
