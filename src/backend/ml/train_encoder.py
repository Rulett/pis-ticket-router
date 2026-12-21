"""Fine-tune an encoder model (mBERT or rubert-tiny2) for ticket classification.

Example:
    python src/backend/ml/train_encoder.py --model bert-base-multilingual-cased --out models/mbert
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from _common import ROOT, load_split
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)

from app.core.config import load_label_mapping
from app.utils.metrics import compute_metrics


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch random generators.

    Args:
        seed: Random seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode(tokenizer, texts, labels, max_length):
    """Tokenize texts without padding; padding is done per batch by the collator.

    Args:
        tokenizer: Hugging Face tokenizer.
        texts: Ticket texts.
        labels: Integer class ids aligned with ``texts``.
        max_length: Maximum sequence length; longer texts are truncated.

    Returns:
        A list of feature dicts with ``input_ids``, ``attention_mask`` and ``labels``.
    """
    enc = tokenizer(list(texts), truncation=True, max_length=max_length)
    return [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i],
             "labels": int(labels[i])} for i in range(len(texts))]


@torch.inference_mode()
def evaluate(model, loader) -> tuple[dict, float]:
    """Evaluate the model on a data loader.

    Args:
        model: Sequence classification model.
        loader: Loader yielding batches with labels.

    Returns:
        A pair of the metrics dict and the mean cross-entropy loss.
    """
    model.eval()
    preds, gold, losses = [], [], []
    for batch in loader:
        out = model(**batch)
        losses.append(out.loss.item())
        preds.extend(out.logits.argmax(-1).tolist())
        gold.extend(batch["labels"].tolist())
    return compute_metrics(gold, preds), float(np.mean(losses))


def main() -> None:
    """Parse arguments, train the model and save weights and experiment logs.

    The weights of the epoch with the best validation macro-F1 are kept. The run
    is logged to ``reports/history_<run>.json`` and appended to
    ``reports/experiments.csv``.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bert-base-multilingual-cased")
    ap.add_argument("--out", default="models/mbert")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-save", action="store_true", help="do not save weights (for hyperparameter search)")
    args = ap.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    label2id, id2label = load_label_mapping()
    run_name = args.run_name or Path(args.out).name

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(label2id), id2label=id2label, label2id=label2id)

    train, val = load_split("train"), load_split("val")
    collate = DataCollatorWithPadding(tokenizer)
    g = torch.Generator().manual_seed(args.seed)
    train_dl = DataLoader(encode(tokenizer, train["text"], train["label_id"].values, args.max_length),
                          batch_size=args.batch_size, shuffle=True, collate_fn=collate, generator=g)
    val_dl = DataLoader(encode(tokenizer, val["text"], val["label_id"].values, args.max_length),
                        batch_size=64, collate_fn=collate)

    no_decay = ("bias", "LayerNorm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optim = torch.optim.AdamW(params, lr=args.lr)
    total = len(train_dl) * args.epochs
    sched = get_linear_schedule_with_warmup(optim, int(total * args.warmup_ratio), total)

    history, best_f1, best_state = [], -1.0, None
    t_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses, t0 = [], time.perf_counter()
        for step, batch in enumerate(train_dl, 1):
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            optim.zero_grad()
            losses.append(loss.item())
            if step % 10 == 0:
                print(f"epoch {epoch} step {step}/{len(train_dl)} loss {np.mean(losses[-10:]):.4f}", flush=True)
        val_m, val_loss = evaluate(model, val_dl)
        rec = {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4), "val_loss": round(val_loss, 4),
               **{f"val_{k}": round(v, 4) for k, v in val_m.items()},
               "epoch_seconds": round(time.perf_counter() - t0, 1)}
        history.append(rec)
        print(rec, flush=True)
        if val_m["macro_f1"] > best_f1:
            best_f1 = val_m["macro_f1"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    train_seconds = time.perf_counter() - t_start
    best_epoch = max(history, key=lambda r: r["val_macro_f1"])["epoch"]
    meta = {"run_name": run_name, "base_model": args.model, "epochs": args.epochs, "lr": args.lr,
            "batch_size": args.batch_size, "max_length": args.max_length, "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio, "seed": args.seed, "best_epoch": best_epoch,
            "best_val_macro_f1": round(best_f1, 4), "train_seconds": round(train_seconds, 1),
            "n_parameters": sum(p.numel() for p in model.parameters()), "history": history}

    if not args.no_save:
        out = ROOT / args.out
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out)
        tokenizer.save_pretrained(out)
        (out / "training_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / f"history_{run_name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    exp_path = reports / "experiments.csv"
    row = {k: meta[k] for k in ("run_name", "base_model", "epochs", "lr", "batch_size", "max_length",
                                "best_epoch", "best_val_macro_f1", "train_seconds", "n_parameters")}
    new = not exp_path.exists()
    with exp_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print("Готово:", row)


if __name__ == "__main__":
    main()
