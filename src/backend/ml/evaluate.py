"""Evaluate all trained models on the held-out test set and the challenge set.

Outputs ``reports/evaluation.json``, ``reports/comparison.md``, confusion
matrices, per-ticket predictions and error lists.
"""
from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from _common import ROOT, load_split  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402

from app.core.config import CHALLENGE_PATH, load_label_mapping  # noqa: E402
from app.utils.metrics import compute_metrics  # noqa: E402
from app.services.predictor import load_predictor  # noqa: E402

MODELS = {
    "tfidf_logreg": ("tfidf", ROOT / "models" / "baseline"),
    "rubert_tiny2": ("transformer", ROOT / "models" / "rubert_tiny2"),
    "mbert": ("transformer", ROOT / "models" / "mbert"),
}
FIG_DIR = ROOT / "reports" / "figures"


def plot_cm(cm: np.ndarray, labels: list[str], title: str, path) -> None:
    """Draw a confusion matrix with cell counts and save it as PNG.

    Args:
        cm: Square confusion matrix, rows are true classes.
        labels: Class names in matrix order.
        title: Plot title.
        path: Output file path.
    """
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Предсказанная категория")
    ax.set_ylabel("Истинная категория")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def measure_latency(predictor, texts: list[str], n: int = 50) -> dict:
    """Measure single-ticket latency and batch throughput.

    Args:
        predictor: Loaded model.
        texts: Texts to classify; at least 32 are expected.
        n: Number of single-ticket calls used for latency percentiles.

    Returns:
        A dict with ``p50_ms``, ``p95_ms`` and ``batch32_tickets_per_s``.
    """
    predictor.predict(texts[:2])  # warm-up
    times = []
    for t in texts[:n]:
        s = time.perf_counter()
        predictor.predict([t])
        times.append((time.perf_counter() - s) * 1000)
    s = time.perf_counter()
    predictor.predict(texts[:32])
    batch_s = time.perf_counter() - s
    return {"p50_ms": round(float(np.percentile(times, 50)), 1),
            "p95_ms": round(float(np.percentile(times, 95)), 1),
            "batch32_tickets_per_s": round(32 / batch_s, 1)}


def main() -> None:
    """Evaluate every available model and write the reports."""
    _, id2label = load_label_mapping()
    labels = [id2label[i] for i in range(len(id2label))]
    test = load_split("test")
    test["slice"] = np.where(test["is_noisy"] == 1, "noisy", np.where(test["style"] == "short", "short", "medium_detailed"))
    chal = pd.read_csv(CHALLENGE_PATH)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    for name, (backend, path) in MODELS.items():
        if not path.exists():
            print(f"Пропуск {name}: нет {path}")
            continue
        pred = load_predictor(backend, path)
        res = {}
        for set_name, df, gold_col in (("test", test, "category"), ("challenge", chal, "category")):
            out = pred.predict(df["text"].tolist())
            df = df.assign(pred=[o.category for o in out], conf=[o.confidence for o in out])
            m = compute_metrics(df[gold_col], df["pred"])
            slices = {}
            for s, g in df.groupby("slice"):
                slices[s] = {"n": len(g), **{k: round(v, 4) for k, v in compute_metrics(g[gold_col], g["pred"]).items()}}
            if set_name == "test":
                # overlapping test slices from table 2.4: short, medium/detailed, noisy
                masks = {"short": df["style"] == "short", "medium_detailed": df["style"] != "short",
                         "noisy": df["is_noisy"] == 1}
                slices = {}
                for s_name, mask in masks.items():
                    g = df[mask]
                    slices[s_name] = {"n": int(len(g)), **{k: round(v, 4) for k, v in compute_metrics(g[gold_col], g["pred"]).items()}}
            cm = confusion_matrix(df[gold_col], df["pred"], labels=labels)
            plot_cm(cm, labels, f"{name}: {set_name}", FIG_DIR / f"cm_{name}_{set_name}.png")
            report = classification_report(df[gold_col], df["pred"], labels=labels, output_dict=True, zero_division=0)
            errors = df[df[gold_col] != df["pred"]]
            df.assign(ok=df[gold_col] == df["pred"])[["ticket_id", gold_col, "pred", "conf", "ok", "slice"]].to_csv(
                ROOT / "reports" / f"pred_{name}_{set_name}.csv", index=False)
            errors[["ticket_id", "text", gold_col, "pred", "conf", "slice"]].to_csv(
                ROOT / "reports" / f"errors_{name}_{set_name}.csv", index=False)
            res[set_name] = {"metrics": {k: round(v, 4) for k, v in m.items()}, "slices": slices,
                             "per_class": {lab: {k: round(report[lab][k], 4) for k in ("precision", "recall", "f1-score")}
                                           for lab in labels},
                             "confusion_matrix": cm.tolist(), "n_errors": int(len(errors)),
                             "mean_confidence_correct": round(float(df.loc[df[gold_col] == df["pred"], "conf"].mean()), 4),
                             "mean_confidence_wrong": round(float(errors["conf"].mean()), 4) if len(errors) else None}
        res["latency"] = measure_latency(pred, test["text"].tolist())
        results[name] = res
        print(name, {k: v["metrics"] for k, v in res.items() if k != "latency"}, res["latency"])

    (ROOT / "reports" / "evaluation.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["| Модель | Набор | macro-F1 | accuracy | macro-recall | p50, мс |", "|---|---|---|---|---|---|"]
    for name, res in results.items():
        for s in ("test", "challenge"):
            m = res[s]["metrics"]
            lines.append(f"| {name} | {s} | {m['macro_f1']:.3f} | {m['accuracy']:.3f} | {m['macro_recall']:.3f} | {res['latency']['p50_ms']} |")
    (ROOT / "reports" / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
