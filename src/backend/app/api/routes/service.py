"""Service endpoints: health check and routing configuration."""
from __future__ import annotations

from fastapi import APIRouter

from app import __version__
from app.api.deps import state
from app.schemas.tickets import HealthOut

router = APIRouter()


@router.get("/health", response_model=HealthOut, tags=["service"])
def health() -> HealthOut:
    """Report whether the service is ready to classify tickets.

    Returns:
        ``ok`` with the model name, or ``degraded`` if the model is not loaded.
    """
    loaded = state.predictor is not None
    return HealthOut(status="ok" if loaded else "degraded", model_loaded=loaded,
                     model=state.predictor.name if loaded else None, version=__version__)


@router.get("/v1/categories", tags=["routing"])
def categories() -> dict:
    """List categories with their queues and the confidence threshold.

    Returns:
        The routing configuration currently in use.
    """
    r = state.router
    return {"confidence_threshold": r.threshold,
            "queues": {c: q.__dict__ for c, q in r.queues.items()},
            "fallback_queue": r.fallback.__dict__}
