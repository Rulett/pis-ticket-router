"""Clean, deduplicate and split the raw ticket corpus.

Reads ``data/raw/tickets_raw.csv`` and writes stratified 70/15/15 splits and
``label_mapping.json`` to ``data/processed`` plus a summary to
``reports/eda_summary.txt``.
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

LABEL_MAP = {
    "tech_support": 0,
    "billing": 1,
    "access": 2,
    "product_info": 3,
    "security_incident": 4,
}


def clean_text(text: str) -> str:
    """Remove HTML tags and normalize whitespace.

    Args:
        text: Raw field value; non-strings are treated as empty.

    Returns:
        The cleaned text.
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def remove_near_duplicates(df: pd.DataFrame, threshold: float = 0.85) -> tuple[pd.DataFrame, int]:
    """Drop near-duplicate tickets by TF-IDF cosine similarity.

    For every pair above the threshold the later ticket is dropped.

    Args:
        df: Tickets with a ``text`` column.
        threshold: Cosine similarity at which two tickets are duplicates.

    Returns:
        A pair of the filtered DataFrame and the number of dropped rows.
    """
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    sim = cosine_similarity(vec.fit_transform(df["text"]))
    np.fill_diagonal(sim, 0.0)

    to_drop = set()
    for i in range(len(df)):
        if i in to_drop:
            continue
        dups = np.where(sim[i, i + 1:] >= threshold)[0] + (i + 1)
        to_drop.update(dups.tolist())

    cleaned = df.drop(df.index[list(to_drop)]).reset_index(drop=True)
    return cleaned, len(to_drop)


def sha256_short(path: Path) -> str:
    """Hash a file for the data versioning table.

    Args:
        path: File to hash.

    Returns:
        The first 12 hex digits of the SHA-256 digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def main():
    """Run the full preparation pipeline and print the summary."""
    raw_path = Path("data/raw/tickets_raw.csv")
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("reports").mkdir(exist_ok=True)

    df = pd.read_csv(raw_path)
    raw_total = len(df)

    df["subject"] = df["subject"].fillna("").map(clean_text)
    df["body"] = df["body"].fillna("").map(clean_text)
    df["text"] = (df["subject"] + ". " + df["body"]).str.strip(". ").str.strip()

    # Drop empty and too short tickets
    valid_mask = df["text"].str.split().str.len() >= 3
    dropped_short = int((~valid_mask).sum())
    df = df[valid_mask].copy()

    # Exact duplicates
    before_exact = len(df)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    dropped_exact = before_exact - len(df)

    # Near duplicates
    df, dropped_near = remove_near_duplicates(df, threshold=0.85)
    df["label_id"] = df["category"].map(LABEL_MAP)

    # Stratified 70 / 15 / 15 split
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=42, stratify=df["label_id"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, stratify=temp_df["label_id"]
    )

    p_train = out_dir / "train.csv"
    p_val = out_dir / "val.csv"
    p_test = out_dir / "test.csv"
    p_map = out_dir / "label_mapping.json"

    train_df.to_csv(p_train, index=False, encoding="utf-8")
    val_df.to_csv(p_val, index=False, encoding="utf-8")
    test_df.to_csv(p_test, index=False, encoding="utf-8")
    p_map.write_text(
        json.dumps({"label2id": LABEL_MAP, "id2label": {v: k for k, v in LABEL_MAP.items()}},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary_lines = [
        f"Сырых записей: {raw_total}",
        f"Удалено коротких (<3 слов): {dropped_short}",
        f"Удалено точных дубликатов: {dropped_exact}",
        f"Удалено нечётких дубликатов (cos>=0.85): {dropped_near}",
        f"Итого очищенных записей: {len(df)} (train={len(train_df)}, val={len(val_df)}, test={len(test_df)})",
        "",
        "--- Таблица 2.2 (классы и выборки) ---",
    ]
    for cat in LABEL_MAP:
        tot = int((df["category"] == cat).sum())
        tr = int((train_df["category"] == cat).sum())
        va = int((val_df["category"] == cat).sum())
        te = int((test_df["category"] == cat).sum())
        pct = tot / len(df) * 100
        summary_lines.append(f"{cat:18s} | всего={tot:4d} | train={tr:3d} | val={va:3d} | test={te:3d} | {pct:.1f}%")

    summary_lines += [
        "",
        "--- Таблица 2.5 (SHA-256) ---",
        f"train.csv:          {sha256_short(p_train)}",
        f"val.csv:            {sha256_short(p_val)}",
        f"test.csv:           {sha256_short(p_test)}",
        f"label_mapping.json: {sha256_short(p_map)}",
    ]

    report_text = "\n".join(summary_lines)
    Path("reports/eda_summary.txt").write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()