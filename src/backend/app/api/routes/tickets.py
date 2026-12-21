"""Ticket endpoints: classification, batch classification and operator feedback."""
from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException, Request

from app.api.deps import require_model, save_predictions, state
from app.db.storage import FeedbackRecord, PredictionRecord
from app.schemas.tickets import (BatchIn, BatchOut, ClassificationOut, FeedbackIn, FeedbackOut, QueueOut,
                                 TicketIn)

router = APIRouter(prefix="/v1/tickets")


def classify(tickets: list[TicketIn], request_id: str) -> list[ClassificationOut]:
    """Classify tickets, choose their queues and save the results.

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
    results, records = [], []
    for i, (ticket, pred) in enumerate(zip(tickets, preds)):
        decision = state.router.route(pred.category, pred.confidence)
        rid = request_id if len(texts) == 1 else f"{request_id}-{i}"
        out = ClassificationOut(
            request_id=rid, category=pred.category, confidence=round(pred.confidence, 4),
            probabilities=pred.probabilities, queue=QueueOut(**decision.to_dict()["queue"]),
            needs_manual_review=decision.needs_manual_review, model=predictor.name,
            latency_ms=round(latency, 2))
        results.append(out)
        records.append(PredictionRecord(
            request_id=rid, subject=ticket.subject, body=ticket.body, category=out.category,
            confidence=out.confidence, queue_id=out.queue.queue_id, manual_review=out.needs_manual_review,
            model=out.model, latency_ms=out.latency_ms))
    save_predictions(records)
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


@router.post("/{request_id}/feedback", response_model=FeedbackOut, status_code=201, tags=["feedback"])
def save_feedback(request_id: str, body: FeedbackIn) -> FeedbackOut:
    """Save the category confirmed or corrected by an operator.

    Corrected tickets become labelled examples for further fine-tuning
    (see ``ml/export_feedback.py``).

    Args:
        request_id: Id returned by the classification endpoint.
        body: Correct category and an optional comment.

    Returns:
        The saved decision and whether it differs from the model answer.

    Raises:
        HTTPException: 422 for an unknown category, 404 for an unknown ticket.
    """
    if body.correct_category not in state.router.queues:
        raise HTTPException(status_code=422, detail=f"Неизвестная категория: {body.correct_category}")
    prediction = state.store.get_prediction(request_id)
    if prediction is None:
        raise HTTPException(status_code=404, detail="Обращение с таким request_id не найдено")
    state.store.save_feedback(FeedbackRecord(request_id=request_id, correct_category=body.correct_category,
                                             comment=body.comment))
    return FeedbackOut(request_id=request_id, predicted=prediction.category,
                       correct_category=body.correct_category,
                       model_was_right=prediction.category == body.correct_category)
