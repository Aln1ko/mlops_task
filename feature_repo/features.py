"""Feast entity and FeatureView definitions for author historical features."""

from datetime import timedelta
from pathlib import Path

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float64, Int64, String
from feast.value_type import ValueType

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARQUET_PATH = (PROJECT_ROOT / "data" / "features" / "author_features.parquet").as_posix()

author = Entity(
    name="author",
    join_keys=["author_id"],
    value_type=ValueType.STRING,
    description="Normalized primary author identifier of a news article",
)

author_features_source = FileSource(
    name="author_features_source",
    path=PARQUET_PATH,
    timestamp_field="event_timestamp",
    created_timestamp_column="created_at",
)

author_stats_fv = FeatureView(
    name="author_stats",
    entities=[author],
    ttl=timedelta(days=90),
    schema=[
        Field(name="author_articles_30d", dtype=Int64),
        Field(name="author_avg_headline_len_30d", dtype=Float64),
        Field(name="author_top_category_90d", dtype=String),
        Field(name="feature_version", dtype=String),
    ],
    online=True,
    source=author_features_source,
)
