"""Формує компактний еталонний датасет (reference window) із Train (2012–2014) для Evidently."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from news_classifier.modeling import (  # noqa: E402
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    attach_feast_features,
    impute_author_fallbacks,
    load_cleaned_news,
    split_by_time,
)

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "News_Category_Dataset_v3.json"
FEATURE_REPO_DIR = PROJECT_ROOT / "feature_repo"
PARQUET_PATH = PROJECT_ROOT / "data" / "features" / "author_features.parquet"
OUT_REFERENCE_PATH = PROJECT_ROOT / "configs" / "reference_window.csv"


def main() -> None:
    """Зберігає 500 стратифікованих рядків із Train (2012–2014) у configs/reference_window.csv."""
    raw_df = load_cleaned_news(RAW_DATA_PATH)
    df = attach_feast_features(
        raw_df,
        feature_repo_dir=FEATURE_REPO_DIR,
        parquet_path=PARQUET_PATH,
    )
    train_df, val_df, test_df = split_by_time(df)
    train_df, _, _ = impute_author_fallbacks(train_df, val_df, test_df)

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(train_df.index.to_numpy(), size=500, replace=False)
    ref_df = train_df.loc[sample_idx, [*NUMERIC_COLS, *CATEGORICAL_COLS, "category"]].copy()
    ref_df = ref_df.rename(columns={"category": "predicted_category"}).reset_index(drop=True)

    OUT_REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    ref_df.to_csv(OUT_REFERENCE_PATH, index=False)
    print(f"Збережено еталонну вибірку ({len(ref_df)} рядків) у {OUT_REFERENCE_PATH}")


if __name__ == "__main__":
    main()
