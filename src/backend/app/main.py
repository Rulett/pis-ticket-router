"""Ticket routing REST API built with FastAPI.

Endpoints:
    GET  /health: service health and loaded model.
    GET  /v1/categories: categories, queues and the confidence threshold.
    POST /v1/tickets/classify: classify and route one ticket.
    POST /v1/tickets/classify/batch: classify and route up to 32 tickets.
    POST /v1/tickets/{request_id}/feedback: save the category chosen by an operator.
"""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app import __version__
from app.api.deps import state
from app.api.routes import service, tickets
from app.core.config import ServiceSettings
from app.db.migrate import upgrade_database, wait_for_database
from app.db.storage import create_store
from app.services.predictor import load_predictor
from app.services.routing import Router

logger = logging.getLogger("ticket_router.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load settings and routing rules, migrate the database, open the store and load the model.

    If the model fails to load, the service still starts and ``/health``
    reports the ``degraded`` status.

    Args:
        app: The FastAPI application.

    Yields:
        Control back to FastAPI while the application runs.
    """
    settings = ServiceSettings()
    state.settings = settings
    state.router = Router.from_file(settings.routing_config)
    if settings.database_url:
        wait_for_database(settings.database_url)
        upgrade_database(settings.database_url)
    state.store = create_store(settings.database_url, settings.log_dir)
    logger.info("Хранилище результатов: %s", type(state.store).__name__)
    try:
        state.predictor = load_predictor(settings.backend, settings.model_dir, settings.max_length)
        state.router.validate_labels(state.predictor.labels)
        logger.info("Модель %s загружена из %s", state.predictor.name, settings.model_dir)
    except Exception:
        logger.exception("Не удалось загрузить модель из %s", settings.model_dir)
        state.predictor = None
    yield
    state.store.close()


app = FastAPI(
    title="Ticket Router API",
    description="Автоматическая маршрутизация тикетов техподдержки на основе дообученной encoder-модели",
    version=__version__,
    lifespan=lifespan,
)
app.include_router(service.router)
app.include_router(tickets.router)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    """Attach a request id and the processing time to every response.

    Args:
        request: Incoming request; ``X-Request-ID`` is reused if present.
        call_next: Next handler in the chain.

    Returns:
        The response with ``X-Request-ID`` and ``X-Process-Time-ms`` headers.
    """
    request.state.request_id = request.headers.get("X-Request-ID", uuid.uuid4().hex[:12])
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request.state.request_id
    response.headers["X-Process-Time-ms"] = f"{elapsed:.1f}"
    logger.info("%s %s -> %s %.1f ms", request.method, request.url.path, response.status_code, elapsed)
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    """Return input validation errors in a compact uniform format.

    Args:
        request: The failed request.
        exc: Validation error raised by FastAPI.

    Returns:
        A 422 response with the list of invalid fields.
    """
    errors = [{"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "validation_error", "details": errors,
                                                  "request_id": request.state.request_id})


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    """Log an unexpected error and hide its details from the client.

    Args:
        request: The failed request.
        exc: The raised exception.

    Returns:
        A 500 response with the request id.
    """
    logger.exception("Необработанная ошибка")
    return JSONResponse(status_code=500, content={"error": "internal_error",
                                                  "request_id": getattr(request.state, "request_id", None)})
