"""Storage of classification results and operator feedback.

Every routed ticket is saved together with the model answer, so that wrong
routes can be analysed and the corrected categories can later be used as real
labelled data for further fine-tuning. Two backends are provided:

* ``SqlStore`` keeps the data in a relational database (PostgreSQL in Docker
  Compose, any SQLAlchemy URL in general);
* ``JsonlStore`` appends JSON Lines to local files and is used when no
  database is configured, for example in local runs and unit tests.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import (Boolean, DateTime, Float, ForeignKey, Integer, MetaData, String, Table, Text,
                        Column, create_engine, func, insert, select)
from sqlalchemy.engine import Engine


def utc_now() -> datetime:
    """Return the current time in UTC.

    Returns:
        A timezone-aware datetime.
    """
    return datetime.now(timezone.utc)


@dataclass
class PredictionRecord:
    """One classified ticket.

    Attributes:
        request_id: Id of the request, unique for every ticket.
        subject: Ticket subject.
        body: Ticket text.
        category: Predicted category.
        confidence: Probability of the predicted category.
        queue_id: Chosen queue.
        manual_review: True if the ticket went to manual triage.
        model: Name of the model that made the prediction.
        latency_ms: Inference time per ticket.
        created_at: Time of the prediction.
    """

    request_id: str
    subject: str
    body: str
    category: str
    confidence: float
    queue_id: str
    manual_review: bool
    model: str
    latency_ms: float
    created_at: datetime = field(default_factory=utc_now)


@dataclass
class FeedbackRecord:
    """Category confirmed or corrected by an operator.

    Attributes:
        request_id: Id of the classified ticket.
        correct_category: Category chosen by the operator.
        comment: Optional operator comment.
        created_at: Time of the feedback.
    """

    request_id: str
    correct_category: str
    comment: str = ""
    created_at: datetime = field(default_factory=utc_now)


class PredictionStore(ABC):
    """Interface of a prediction and feedback store."""

    @abstractmethod
    def save_predictions(self, records: list[PredictionRecord]) -> None:
        """Save classified tickets.

        Args:
            records: Records to save.
        """

    @abstractmethod
    def get_prediction(self, request_id: str) -> PredictionRecord | None:
        """Find a classified ticket.

        Args:
            request_id: Id of the ticket.

        Returns:
            The record, or None if there is no such ticket.
        """

    @abstractmethod
    def save_feedback(self, record: FeedbackRecord) -> None:
        """Save an operator decision.

        Args:
            record: Feedback to save.
        """

    @abstractmethod
    def labelled_tickets(self) -> list[dict]:
        """Return tickets with the latest operator category.

        Returns:
            Dicts with ``request_id``, ``subject``, ``body``, ``predicted``
            and ``label`` keys, ready to be exported as training data.
        """

    def close(self) -> None:
        """Release resources held by the store."""


metadata = MetaData()

predictions = Table(
    "predictions", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("request_id", String(64), nullable=False, unique=True),
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
    Column("subject", String(300), nullable=False, default=""),
    Column("body", Text, nullable=False),
    Column("category", String(64), nullable=False, index=True),
    Column("confidence", Float, nullable=False),
    Column("queue_id", String(64), nullable=False),
    Column("manual_review", Boolean, nullable=False),
    Column("model", String(128), nullable=False),
    Column("latency_ms", Float, nullable=False),
)

feedback = Table(
    "feedback", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("request_id", String(64), ForeignKey("predictions.request_id", ondelete="CASCADE"),
           nullable=False, index=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("correct_category", String(64), nullable=False),
    Column("comment", Text, nullable=False, default=""),
)


class SqlStore(PredictionStore):
    """Store backed by a relational database through SQLAlchemy.

    Tables are created on start if they do not exist.

    Args:
        url: SQLAlchemy database URL, e.g.
            ``postgresql+psycopg://user:password@db:5432/ticket_router``.
    """

    def __init__(self, url: str):
        self.engine: Engine = create_engine(url, pool_pre_ping=True)
        metadata.create_all(self.engine)

    def save_predictions(self, records: list[PredictionRecord]) -> None:
        """Insert classified tickets in one transaction.

        Args:
            records: Records to save.
        """
        if not records:
            return
        with self.engine.begin() as conn:
            conn.execute(insert(predictions), [asdict(r) for r in records])

    def get_prediction(self, request_id: str) -> PredictionRecord | None:
        """Find a classified ticket by its request id.

        Args:
            request_id: Id of the ticket.

        Returns:
            The record, or None if there is no such ticket.
        """
        with self.engine.connect() as conn:
            row = conn.execute(select(predictions).where(predictions.c.request_id == request_id)).first()
        if row is None:
            return None
        data = dict(row._mapping)
        data.pop("id")
        return PredictionRecord(**data)

    def save_feedback(self, record: FeedbackRecord) -> None:
        """Insert an operator decision.

        Args:
            record: Feedback to save.
        """
        with self.engine.begin() as conn:
            conn.execute(insert(feedback), [asdict(record)])

    def labelled_tickets(self) -> list[dict]:
        """Return tickets joined with the latest operator category.

        Returns:
            One dict per ticket that has feedback.
        """
        latest = (select(feedback.c.request_id, func.max(feedback.c.id).label("fid"))
                  .group_by(feedback.c.request_id).subquery())
        query = (select(predictions.c.request_id, predictions.c.subject, predictions.c.body,
                        predictions.c.category.label("predicted"), feedback.c.correct_category.label("label"))
                 .join(latest, latest.c.request_id == predictions.c.request_id)
                 .join(feedback, feedback.c.id == latest.c.fid)
                 .order_by(predictions.c.id))
        with self.engine.connect() as conn:
            return [dict(r._mapping) for r in conn.execute(query)]

    def close(self) -> None:
        """Close all pooled connections."""
        self.engine.dispose()


class JsonlStore(PredictionStore):
    """Store that appends JSON Lines to two local files.

    Args:
        log_dir: Directory for ``requests.jsonl`` and ``feedback.jsonl``.
    """

    def __init__(self, log_dir: Path):
        self.predictions_path = Path(log_dir) / "requests.jsonl"
        self.feedback_path = Path(log_dir) / "feedback.jsonl"

    @staticmethod
    def _append(path: Path, rows: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    @staticmethod
    def _read(path: Path) -> list[dict]:
        if not path.exists():
            return []
        with path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def save_predictions(self, records: list[PredictionRecord]) -> None:
        """Append classified tickets to ``requests.jsonl``.

        Args:
            records: Records to save.
        """
        self._append(self.predictions_path, [asdict(r) for r in records])

    def get_prediction(self, request_id: str) -> PredictionRecord | None:
        """Find a classified ticket by scanning ``requests.jsonl``.

        Args:
            request_id: Id of the ticket.

        Returns:
            The record, or None if there is no such ticket.
        """
        for row in self._read(self.predictions_path):
            if row["request_id"] == request_id:
                row["created_at"] = datetime.fromisoformat(row["created_at"])
                return PredictionRecord(**row)
        return None

    def save_feedback(self, record: FeedbackRecord) -> None:
        """Append an operator decision to ``feedback.jsonl``.

        Args:
            record: Feedback to save.
        """
        self._append(self.feedback_path, [asdict(record)])

    def labelled_tickets(self) -> list[dict]:
        """Join both files by request id, keeping the latest feedback.

        Returns:
            One dict per ticket that has feedback.
        """
        labels = {row["request_id"]: row["correct_category"] for row in self._read(self.feedback_path)}
        return [{"request_id": r["request_id"], "subject": r["subject"], "body": r["body"],
                 "predicted": r["category"], "label": labels[r["request_id"]]}
                for r in self._read(self.predictions_path) if r["request_id"] in labels]


def create_store(database_url: str | None, log_dir: Path) -> PredictionStore:
    """Choose the store from the configuration.

    Args:
        database_url: SQLAlchemy URL; if empty, files are used.
        log_dir: Directory for the file store.

    Returns:
        A ``SqlStore`` if a database URL is given, otherwise a ``JsonlStore``.
    """
    if database_url:
        return SqlStore(database_url)
    return JsonlStore(log_dir)
