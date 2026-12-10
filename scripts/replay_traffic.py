"""Скрипт відтворення трафіку (baseline та ін'єкція дрейфу) на POST /predict ML-сервісу."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from news_classifier.modeling import (  # noqa: E402
    attach_feast_features,
    impute_author_fallbacks,
    load_cleaned_news,
    split_by_time,
)

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "News_Category_Dataset_v3.json"
FEATURE_REPO_DIR = PROJECT_ROOT / "feature_repo"
PARQUET_PATH = PROJECT_ROOT / "data" / "features" / "author_features.parquet"


def parse_args() -> argparse.Namespace:
    """Розбирає параметри запуску відтворення трафіку."""
    parser = argparse.ArgumentParser(description="Replay held-out news traffic to ML service.")
    parser.add_argument(
        "--mode",
        choices=["baseline", "drift"],
        required=True,
        help="Режим: baseline (незмінені статті) або drift (ін'єкція зсуву в частку рядків).",
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8000/predict",
        help="URL ендпоїнта /predict.",
    )
    parser.add_argument(
        "--num-rows",
        type=int,
        default=200,
        help="Кількість статей у партії.",
    )
    parser.add_argument(
        "--drift-fraction",
        type=float,
        default=0.35,
        help="Частка рядків із перетворенням у режимі drift (за замовчуванням 0.35 = 35%).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed для відтворюваності вибірки.")
    return parser.parse_args()


def _load_heldout_slice(mode: str, num_rows: int, seed: int) -> pd.DataFrame:
    """Повертає неперетинні зрізи з Test (2016): H1 для baseline, H2 для drift."""
    raw_df = load_cleaned_news(RAW_DATA_PATH)
    df = attach_feast_features(
        raw_df,
        feature_repo_dir=FEATURE_REPO_DIR,
        parquet_path=PARQUET_PATH,
    )
    train_df, val_df, test_df = split_by_time(df)
    _, _, test_df = impute_author_fallbacks(train_df, val_df, test_df)

    cutoff = date(2016, 7, 1)
    if mode == "baseline":
        pool = test_df[test_df["article_date"] < cutoff].copy()
    else:
        pool = test_df[test_df["article_date"] >= cutoff].copy()

    rng = np.random.default_rng(seed)
    chosen_idx = rng.choice(pool.index.to_numpy(), size=min(num_rows, len(pool)), replace=False)
    return pool.loc[chosen_idx].sort_values("article_date").reset_index(drop=True)


def main() -> None:
    """Відправляє партію статей на ML-сервіс та виводить зведену статистику."""
    args = parse_args()
    batch = _load_heldout_slice(mode=args.mode, num_rows=args.num_rows, seed=args.seed)

    rng = np.random.default_rng(args.seed + 100)
    affected_mask = np.zeros(len(batch), dtype=bool)
    if args.mode == "drift":
        n_affected = int(round(len(batch) * args.drift_fraction))
        affected_indices = rng.choice(len(batch), size=n_affected, replace=False)
        affected_mask[affected_indices] = True

    print(
        f"Відправка {len(batch)} запитів у режимі '{args.mode}' на {args.url} "
        f"(змінених рядків: {int(affected_mask.sum())}/{len(batch)})..."
    )

    session = requests.Session()
    t_start = time.perf_counter()
    latencies: list[float] = []
    review_count = 0
    errors = 0

    for idx, row in batch.iterrows():
        headline = str(row["headline"])
        short_desc = str(row["short_description"])
        author = "" if str(row["author_id"]) == "__unknown__" else str(row["author_id"])
        author_articles = float(row["author_articles_30d"])
        author_avg_len = float(row["author_avg_headline_len_30d"])
        author_top_cat = str(row["author_top_category_90d"])

        # Унікальна часова мітка в межах дня статті зберігає day_of_week та порядок вікон
        ts_iso = f"{row['article_date']}T12:{(int(idx) // 60) % 60:02d}:{int(idx) % 60:02d}Z"

        if affected_mask[int(idx)]:
            author = ""
            ts_iso = f"2016-09-05T12:{(int(idx) // 60) % 60:02d}:{int(idx) % 60:02d}Z"

        payload = {
            "headline": headline,
            "short_description": short_desc,
            "authors": author,
            "timestamp": ts_iso,
            "author_articles_30d": author_articles,
            "author_avg_headline_len_30d": author_avg_len,
            "author_top_category_90d": author_top_cat,
        }

        resp = session.post(args.url, json=payload, timeout=15)
        if resp.status_code != 200:
            errors += 1
            continue

        body = resp.json()
        latencies.append(float(body["latency_ms"]))
        if body.get("needs_manual_review"):
            review_count += 1

    elapsed_s = time.perf_counter() - t_start
    p50 = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95 = float(np.percentile(latencies, 95)) if latencies else 0.0
    print(
        f"Готово за {elapsed_s:.2f} с | успішно={len(latencies)}, помилок={errors} | "
        f"p50={p50:.2f} мс, p95={p95:.2f} мс | low_conf_review={review_count}/{len(latencies)}"
    )


if __name__ == "__main__":
    main()
