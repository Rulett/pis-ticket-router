"""Loading of trained models and a common inference interface."""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Prediction:
    """Model output for a single ticket.

    Attributes:
        category: Most probable category.
        confidence: Probability of ``category``.
        probabilities: Probabilities of all categories, rounded to 4 digits.
    """

    category: str
    confidence: float
    probabilities: dict[str, float]


class BasePredictor(ABC):
    """Common interface of the baseline and the encoder models.

    Attributes:
        name: Model name reported by the API.
        labels: Category names ordered by class id.
    """

    name: str = "base"
    labels: list[str]

    @abstractmethod
    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Compute class probabilities.

        Args:
            texts: Ticket texts.

        Returns:
            A matrix of shape ``(len(texts), len(self.labels))``.
        """

    def predict(self, texts: list[str]) -> list[Prediction]:
        """Classify tickets.

        Args:
            texts: Ticket texts.

        Returns:
            One prediction per input text, in the same order.
        """
        probs = self.predict_proba(texts)
        result = []
        for row in probs:
            idx = int(np.argmax(row))
            result.append(
                Prediction(
                    category=self.labels[idx],
                    confidence=float(row[idx]),
                    probabilities={lab: round(float(p), 4) for lab, p in zip(self.labels, row)},
                )
            )
        return result


class TfidfPredictor(BasePredictor):
    """Baseline model: TF-IDF features and logistic regression.

    Args:
        model_dir: Directory with ``model.joblib`` holding ``pipeline`` and ``labels``.
    """

    name = "tfidf_logreg"

    def __init__(self, model_dir: Path) -> None:
        import joblib

        bundle = joblib.load(Path(model_dir) / "model.joblib")
        self.pipeline = bundle["pipeline"]
        self.labels = bundle["labels"]

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Compute class probabilities with the scikit-learn pipeline.

        Args:
            texts: Ticket texts.

        Returns:
            A matrix of shape ``(len(texts), n_classes)``.
        """
        return self.pipeline.predict_proba(texts)


class TransformerPredictor(BasePredictor):
    """Fine-tuned encoder model (mBERT or rubert-tiny2) with a classification head.

    Args:
        model_dir: Directory saved with ``save_pretrained``.
        max_length: Maximum tokenized sequence length; longer texts are truncated.
        batch_size: Number of texts per forward pass.
    """

    def __init__(self, model_dir: Path, max_length: int = 256, batch_size: int = 32) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()
        cfg = self.model.config
        self.labels = [cfg.id2label[i] for i in range(cfg.num_labels)]
        self.max_length = max_length
        self.batch_size = batch_size
        meta_path = Path(model_dir) / "training_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.name = meta.get("run_name", Path(model_dir).name)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Compute class probabilities with softmax over the model logits.

        Args:
            texts: Ticket texts.

        Returns:
            A matrix of shape ``(len(texts), n_classes)``.
        """
        out = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                chunk = texts[start : start + self.batch_size]
                enc = self.tokenizer(
                    chunk,
                    truncation=True,
                    max_length=self.max_length,
                    padding=True,
                    return_tensors="pt",
                )
                logits = self.model(**enc).logits
                out.append(self.torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(out, axis=0)


def load_predictor(backend: str, model_dir: Path, max_length: int = 256) -> BasePredictor:
    """Create a predictor by backend name.

    Args:
        backend: ``"transformer"`` for an encoder model or ``"tfidf"`` for the baseline.
        model_dir: Directory with the trained model.
        max_length: Maximum sequence length for the encoder model.

    Returns:
        A ready-to-use predictor.

    Raises:
        ValueError: If the backend name is unknown.
    """
    if backend == "tfidf":
        return TfidfPredictor(model_dir)
    if backend == "transformer":
        return TransformerPredictor(model_dir, max_length=max_length)
    raise ValueError(f"Неизвестный бэкенд модели: {backend}")
