"""Mapping of a predicted category to a support queue."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Queue:
    """Support queue description.

    Attributes:
        queue_id: Queue identifier in the service desk, e.g. ``L2-TECH``.
        name: Human-readable queue name.
        priority: Ticket priority in the queue.
        sla_hours: Reaction time in hours.
    """

    queue_id: str
    name: str
    priority: str
    sla_hours: int


@dataclass(frozen=True)
class RoutingDecision:
    """Result of routing one ticket.

    Attributes:
        category: Predicted category.
        confidence: Model confidence in the category.
        queue: Queue the ticket is sent to.
        needs_manual_review: True if confidence is below the threshold and the
            ticket goes to the manual triage queue.
    """

    category: str
    confidence: float
    queue: Queue
    needs_manual_review: bool

    def to_dict(self) -> dict:
        """Convert the decision to a JSON-serializable dict.

        Returns:
            The decision with the queue as a nested dict.
        """
        data = asdict(self)
        data["queue"] = asdict(self.queue)
        return data


class Router:
    """Routing rules: category to queue, low confidence to manual triage.

    Args:
        queues: Queue for every category.
        fallback: Manual triage queue for low-confidence predictions.
        threshold: Confidence threshold in ``[0, 1]``.

    Raises:
        ValueError: If the threshold is outside ``[0, 1]``.
    """

    def __init__(self, queues: dict[str, Queue], fallback: Queue, threshold: float) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("confidence_threshold должен лежать в диапазоне [0; 1]")
        self.queues = queues
        self.fallback = fallback
        self.threshold = threshold

    @classmethod
    def from_file(cls, path: Path) -> "Router":
        """Build a router from a JSON config.

        Args:
            path: Path to ``routing.json`` with ``queues``, ``fallback_queue`` and
                ``confidence_threshold`` keys.

        Returns:
            A configured router.
        """
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        queues = {cat: Queue(**q) for cat, q in cfg["queues"].items()}
        return cls(queues, Queue(**cfg["fallback_queue"]), float(cfg["confidence_threshold"]))

    def validate_labels(self, labels: list[str]) -> None:
        """Check that every model label has a queue.

        Args:
            labels: Category names known to the model.

        Raises:
            ValueError: If some labels have no queue in the config.
        """
        missing = sorted(set(labels) - set(self.queues))
        if missing:
            raise ValueError(f"Нет очередей для категорий: {', '.join(missing)}")

    def route(self, category: str, confidence: float) -> RoutingDecision:
        """Choose a queue for a classified ticket.

        Args:
            category: Predicted category.
            confidence: Model confidence in the category.

        Returns:
            The routing decision.

        Raises:
            KeyError: If the category is not in the config.
        """
        if category not in self.queues:
            raise KeyError(f"Неизвестная категория: {category}")
        low = confidence < self.threshold
        queue = self.fallback if low else self.queues[category]
        return RoutingDecision(category, round(float(confidence), 4), queue, low)
