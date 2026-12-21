"""Ticket endpoints: classification and batch classification."""
from __future__ import annotations

import time

from fastapi import APIRouter, Request

from app.api.deps import require_model, state, write_request_log
from app.schemas.tickets import BatchIn, BatchOut, ClassificationOut, QueueOut, TicketIn

router = APIRouter(prefix="/v1/tickets")


def classify(tickets: list[TicketIn], request_id: str) -> list[ClassificationOut]:
    """Classify tickets, choose their queues and log the results.

    Args:
        tickets: Validated input tickets.
        request_id: Id of the HTTP request; batch items get an index suffix.

    Returns:
        One classification result per ticket.
    """
    predictor = require_model()
    texts = [t.as_text() for t in tickets]
    start = time.perf_counter()
    preds = predictor.predict(texts)
    latency = (time.perf_counter() - start) * 1000 / len(texts)
    results = []
    for i, (text, pred) in enumerate(zip(texts, preds)):
        decision = state.router.route(pred.category, pred.confidence)
        rid = request_id if len(texts) == 1 else f"{request_id}-{i}"
        out = ClassificationOut(
            request_id=rid, category=pred.category, confidence=round(pred.confidence, 4),
            probabilities=pred.probabilities, queue=QueueOut(**decision.to_dict()["queue"]),
            needs_manual_review=decision.needs_manual_review, model=predictor.name,
            latency_ms=round(latency, 2))
        results.append(out)
        write_request_log({"ts": time.time(), "request_id": rid, "text": text, "category": out.category,
                           "confidence": out.confidence, "queue_id": out.queue.queue_id,
                           "manual_review": out.needs_manual_review, "model": out.model,
                           "latency_ms": out.latency_ms})
    return results


@router.post("/classify", response_model=ClassificationOut, tags=["inference"])
def classify_one(ticket: TicketIn, request: Request) -> ClassificationOut:
    """Classify and route one ticket.

    Args:
        ticket: Ticket subject and body.
        request: Current request, used for the request id.

    Returns:
        Category, probabilities and the chosen queue.
    """
    return classify([ticket], request.state.request_id)[0]


@router.post("/classify/batch", response_model=BatchOut, tags=["inference"])
def classify_batch(batch: BatchIn, request: Request) -> BatchOut:
    """Classify and route up to 32 tickets in one request.

    Args:
        batch: List of tickets.
        request: Current request, used for the request id.

    Returns:
        Results in the order of the input tickets.
    """
    return BatchOut(results=classify(batch.tickets, request.state.request_id))
