"""Exploratory data analysis: plots and length statistics for report section 2."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from transformers import AutoTokenizer


def main():
    """Build the class distribution and token length plots and extend ``eda_summary.txt``."""
    train_df = pd.read_csv("data/processed/train.csv").assign(split="train")
    val_df = pd.read_csv("data/processed/val.csv").assign(split="val")
    test_df = pd.read_csv("data/processed/test.csv").assign(split="test")
    df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
    df["word_count"] = df["text"].str.split().str.len()
    df["token_count"] = df["text"].map(lambda x: len(tokenizer.encode(x, truncation=False)))

    stats = df[["word_count", "token_count"]].describe(percentiles=[0.5, 0.95, 0.99])

    # 1. Class distribution by split (figure 2.1)
    ct = pd.crosstab(df["category"], df["split"])[["train", "val", "test"]]
    ax = ct.plot(kind="bar", stacked=True, figsize=(8.2, 4.6), color=["#2563eb", "#60a5fa", "#93c5fd"])
    ax.set_title("Распределение тикетов по категориям и выборкам")
    ax.set_xlabel("Категория")
    ax.set_ylabel("Количество обращений")
    ax.legend(["train (70%)", "val (15%)", "test (15%)"])
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig("reports/class_distribution.png", dpi=200)
    plt.close()

    # 2. Histogram of mBERT token lengths (figure 2.2)
    plt.figure(figsize=(8.2, 4.6))
    plt.hist(df["token_count"], bins=30, color="#2563eb", edgecolor="black", alpha=0.85)
    p95 = df["token_count"].quantile(0.95)
    p99 = df["token_count"].quantile(0.99)
    plt.axvline(p95, color="#f59e0b", linestyle="--", linewidth=2, label=f"95-й перцентиль = {int(p95)} ток.")
    plt.axvline(p99, color="#dc2626", linestyle="-.", linewidth=2, label=f"99-й перцентиль = {int(p99)} ток.")
    plt.title("Распределение длины обращений в токенах mBERT (WordPiece)")
    plt.xlabel("Количество токенов")
    plt.ylabel("Количество тикетов")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/token_lengths.png", dpi=200)
    plt.close()

    # Append length statistics to eda_summary.txt
    lines = [
        "",
        "--- Таблица 2.3 (Длина в словах и токенах mBERT) ---",
        f"Мин:        слова={int(stats.loc['min', 'word_count'])} | токены={int(stats.loc['min', 'token_count'])}",
        f"Медиана:    слова={int(stats.loc['50%', 'word_count'])} | токены={int(stats.loc['50%', 'token_count'])}",
        f"Среднее:    слова={stats.loc['mean', 'word_count']:.1f} | токены={stats.loc['mean', 'token_count']:.1f}",
        f"95-й перц.: слова={int(stats.loc['95%', 'word_count'])} | токены={int(stats.loc['95%', 'token_count'])}",
        f"99-й перц.: слова={int(stats.loc['99%', 'word_count'])} | токены={int(stats.loc['99%', 'token_count'])}",
        f"Макс:       слова={int(stats.loc['max', 'word_count'])} | токены={int(stats.loc['max', 'token_count'])}",
        "",
        "--- Срезы test.csv для Таблицы 2.4 ---",
        f"Короткие тикеты (short):        {int((test_df['style'] == 'short').sum())}",
        f"Средние и подробные:            {int((test_df['style'] != 'short').sum())}",
        f"Зашумлённые (is_noisy == 1):    {int((test_df['is_noisy'] == 1).sum())}",
    ]
    extra = "\n".join(lines)
    summary_path = Path("reports/eda_summary.txt")
    prev = summary_path.read_text(encoding="utf-8") if summary_path.exists() else ""
    summary_path.write_text(prev + extra, encoding="utf-8")
    print(extra)


if __name__ == "__main__":
    main()