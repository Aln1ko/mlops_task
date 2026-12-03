"""Demonstrates point-in-time correctness in Feast offline retrieval."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from feast import FeatureStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARQUET_PATH = PROJECT_ROOT / "data" / "features" / "author_features.parquet"
FEATURE_REPO_PATH = PROJECT_ROOT / "feature_repo"


def main() -> None:
    df = pd.read_parquet(PARQUET_PATH)
    df["event_timestamp"] = pd.to_datetime(df["event_timestamp"], utc=True)

    # Знаходимо автора (окрім '__unknown__'), для якого є щонайменше два зрізи
    # зі зміненою кількістю статей, щоб наочно показати відсутність зазирання в майбутнє.
    candidates = df[df["author_id"] != "__unknown__"].sort_values(["author_id", "event_timestamp"])
    chosen_author: str | None = None
    author_rows = pd.DataFrame()

    for author_id, group in candidates.groupby("author_id"):
        if len(group) >= 2 and group["author_articles_30d"].nunique() > 1:
            chosen_author = str(author_id)
            author_rows = group.reset_index(drop=True)
            break

    if chosen_author is None:
        multi = candidates.groupby("author_id").filter(lambda g: len(g) >= 2)
        if multi.empty:
            raise RuntimeError(
                "У author_features.parquet менше двох часових зрізів. "
                "Запустіть ETL щонайменше для 2 місяців (напр. 2012-01 та 2012-02)."
            )
        chosen_author = str(multi.iloc[0]["author_id"])
        author_rows = multi[multi["author_id"] == chosen_author].reset_index(drop=True)

    t1: pd.Timestamp = author_rows.loc[0, "event_timestamp"]
    t2: pd.Timestamp = author_rows.loc[1, "event_timestamp"]
    t_between = t1 + (t2 - t1) / 2

    print("=== 1. Два послідовні рядки фіч у Feature Table ===")
    cols = [
        "author_id",
        "event_timestamp",
        "author_articles_30d",
        "author_avg_headline_len_30d",
        "author_top_category_90d",
        "feature_version",
    ]
    print(author_rows[cols].to_string(index=False))

    entity_df = pd.DataFrame(
        {
            "author_id": [chosen_author],
            "event_timestamp": [t_between],
        }
    )
    print("\n=== 2. Entity DataFrame із міткою часу між t1 та t2 ===")
    print(entity_df.to_string(index=False))

    store = FeatureStore(repo_path=str(FEATURE_REPO_PATH))
    pit_df = store.get_historical_features(
        entity_df=entity_df,
        features=[
            "author_stats:author_articles_30d",
            "author_stats:author_avg_headline_len_30d",
            "author_stats:author_top_category_90d",
            "author_stats:feature_version",
        ],
    ).to_df()

    print("\n=== 3. Результат Feast get_historical_features (повернуто рядок t1) ===")
    print(pit_df.to_string(index=False))


if __name__ == "__main__":
    main()
