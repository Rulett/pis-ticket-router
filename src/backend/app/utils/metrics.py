"""Classification quality metrics shared by all evaluation scripts."""
from __future__ import annotations

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    """Compute the project's quality metrics.

    Macro-F1 is the primary metric; accuracy and macro-recall are the additional
    ones, macro-precision is reported for error analysis.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels, same length as ``y_true``.

    Returns:
        A dict with ``macro_f1``, ``accuracy``, ``macro_recall`` and ``macro_precision``.
    """
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
    }
