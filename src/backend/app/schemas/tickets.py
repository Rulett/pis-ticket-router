"""Pydantic request and response schemas of the REST API."""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class TicketIn(BaseModel):
    """Incoming ticket.

    Attributes:
        subject: Optional ticket subject, up to 300 characters.
        body: Ticket text, 1 to 5000 characters and at least two words.
    """

    subject: str = Field("", max_length=300, description="Тема обращения")
    body: str = Field(..., min_length=1, max_length=5000, description="Текст обращения")

    @field_validator("body")
    @classmethod
    def body_not_blank(cls, v: str) -> str:
        """Reject texts that are too short to classify.

        Args:
            v: Ticket body.

        Returns:
            The unchanged body.

        Raises:
            ValueError: If the body has fewer than two words.
        """
        if len(v.split()) < 2:
            raise ValueError("Текст обращения должен содержать не менее двух слов")
        return v

    def as_text(self) -> str:
        """Join the fields the same way as in data preparation.

        Returns:
            ``"<subject>. <body>"`` with normalized whitespace, or the body alone
            if the subject is empty.
        """
        subject = " ".join(self.subject.split())
        body = " ".join(self.body.split())
        return f"{subject}. {body}".strip(". ").strip() if subject else body


class BatchIn(BaseModel):
    """Batch request.

    Attributes:
        tickets: From 1 to 32 tickets.
    """

    tickets: list[TicketIn] = Field(..., min_length=1, max_length=32)


class QueueOut(BaseModel):
    """Queue chosen for a ticket.

    Attributes:
        queue_id: Queue identifier.
        name: Queue name.
        priority: Ticket priority.
        sla_hours: Reaction time in hours.
    """

    queue_id: str
    name: str
    priority: str
    sla_hours: int


class ClassificationOut(BaseModel):
    """Classification and routing result for one ticket.

    Attributes:
        request_id: Request id, with an index suffix for batch items.
        category: Predicted category.
        confidence: Probability of the predicted category.
        probabilities: Probabilities of all categories.
        queue: Chosen queue.
        needs_manual_review: True if the ticket was sent to manual triage.
        model: Name of the model that made the prediction.
        latency_ms: Model inference time per ticket.
    """

    request_id: str
    category: str
    confidence: float = Field(..., ge=0, le=1)
    probabilities: dict[str, float]
    queue: QueueOut
    needs_manual_review: bool
    model: str
    latency_ms: float


class BatchOut(BaseModel):
    """Batch response.

    Attributes:
        results: Results in the order of the input tickets.
    """

    results: list[ClassificationOut]


class HealthOut(BaseModel):
    """Service health.

    Attributes:
        status: ``ok`` or ``degraded``.
        model_loaded: Whether the model is loaded.
        model: Model name, if loaded.
        version: Service version.
    """

    status: str
    model_loaded: bool
    model: str | None
    version: str


class FeedbackIn(BaseModel):
    """Operator decision on a classified ticket.

    Attributes:
        correct_category: Category chosen by the operator.
        comment: Optional comment, up to 1000 characters.
    """

    correct_category: str = Field(..., min_length=1, max_length=64, description="Верная категория")
    comment: str = Field("", max_length=1000, description="Комментарий оператора")


class FeedbackOut(BaseModel):
    """Saved operator decision.

    Attributes:
        request_id: Id of the ticket.
        predicted: Category predicted by the model.
        correct_category: Category chosen by the operator.
        model_was_right: Whether the model answer was confirmed.
    """

    request_id: str
    predicted: str
    correct_category: str
    model_was_right: bool
