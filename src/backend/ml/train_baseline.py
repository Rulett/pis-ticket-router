"""Train the baseline: TF-IDF and logistic regression tuned on the validation split.

Saves the best pipeline to ``models/baseline`` and the grid results to
``reports/baseline_grid.csv``.
"""
from __future__ import annotations

import itertools
import json
import time

import joblib
import pandas as pd
from _common import ROOT, load_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline

from app.core.config import load_label_mapping
from app.utils.metrics import compute_metrics

GRID = {
    "ngram_range": [(1, 1), (1, 2)],
    "C": [0.1, 1.0, 10.0],
}


def build_pipeline(ngram_range: tuple[int, int], C: float) -> Pipeline:
    """Build an untrained TF-IDF + logistic regression pipeline.

    Args:
        ngram_range: Word n-gram range for TF-IDF.
        C: Inverse L2 regularization strength.

    Returns:
        A scikit-learn pipeline.
    """
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=ngram_range, min_df=2, sublinear_tf=True, lowercase=True)),
            ("clf", LogisticRegression(C=C, max_iter=2000, random_state=42)),
        ]
    )


def main() -> None:
    """Run the grid search, refit the best configuration and save it.

    Configurations are compared by validation macro-F1, ties are broken by the
    lower log-loss.
    """
    _, id2label = load_label_mapping()
    labels = [id2label[i] for i in range(len(id2label))]
    train, val = load_split("train"), load_split("val")

    rows, best = [], None
    for ngram, C in itertools.product(GRID["ngram_range"], GRID["C"]):
        pipe = build_pipeline(ngram, C)
        t0 = time.perf_counter()
        pipe.fit(train["text"], train["label_id"])
        fit_s = time.perf_counter() - t0
        m = compute_metrics(val["label_id"], pipe.predict(val["text"]))
        ll = log_loss(val["label_id"], pipe.predict_proba(val["text"]))
        rows.append({"model": "tfidf_logreg", "ngram_range": f"{ngram[0]}-{ngram[1]}", "C": C,
                     "val_macro_f1": round(m["macro_f1"], 4), "val_accuracy": round(m["accuracy"], 4),
                     "val_log_loss": round(ll, 4),
                     "fit_seconds": round(fit_s, 2)})
        print(rows[-1])
        # primary key macro-F1, tie-break by lower log-loss (better calibration)
        key = (m["macro_f1"], -ll)
        if best is None or key > best[0]:
            best = (key, ngram, C)

    _, ngram, C = best
    final = build_pipeline(ngram, C).fit(train["text"], train["label_id"])
    out = ROOT / "models" / "baseline"
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": final, "labels": labels}, out / "model.joblib")
    meta = {"run_name": "tfidf_logreg", "ngram_range": list(ngram), "C": C,
            "vocab_size": len(final.named_steps["tfidf"].vocabulary_)}
    (out / "training_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "reports").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT / "reports" / "baseline_grid.csv", index=False)
    print("Лучшая конфигурация:", meta)


if __name__ == "__main__":
    main()
