"""Export tickets checked by operators as a labelled data set for fine-tuning.

Reads predictions joined with the latest operator category from the store
configured by ``DATABASE_URL`` (or the JSON Lines files in ``LOG_DIR``) and
writes them in the format of ``data/processed``: ``subject``, ``body``,
``category``, ``text`` and ``label_id``. The file can be added to the training
split before running ``train_encoder.py`` again.

Usage:
    DATABASE_URL=postgresql+psycopg://router:router@localhost:5432/ticket_router \\
        python src/backend/ml/export_feedback.py --out data/feedback/labelled.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from _common import ROOT

from app.core.config import ServiceSettings, load_label_mapping
from app.db.storage import create_store


def main() -> None:
    """Parse arguments, read labelled tickets and save them to CSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "feedback" / "labelled.csv")
    parser.add_argument("--only-errors", action="store_true",
                        help="export only tickets where the operator changed the category")
    args = parser.parse_args()

    settings = ServiceSettings()
    store = create_store(settings.database_url, settings.log_dir)
    rows = store.labelled_tickets()
    store.close()

    label2id, _ = load_label_mapping()
    df = pd.DataFrame(rows, columns=["request_id", "subject", "body", "predicted", "label"])
    if args.only_errors:
        df = df[df["predicted"] != df["label"]]
    df = df[df["label"].isin(label2id)]
    subject = df["subject"].fillna("").str.strip()
    df["text"] = (subject + ". " + df["body"]).where(subject != "", df["body"])
    df = df.rename(columns={"request_id": "ticket_id", "label": "category"})
    df["label_id"] = df["category"].map(label2id)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df[["ticket_id", "subject", "body", "category", "predicted", "text", "label_id"]].to_csv(args.out, index=False)
    changed = int((df["predicted"] != df["category"]).sum())
    print(f"Exported {len(df)} tickets ({changed} corrected by operators) to {args.out}")


if __name__ == "__main__":
    main()
