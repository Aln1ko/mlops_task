"""Airflow 3 monthly ETL DAG for HuffPost News Classification."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from airflow.sdk import dag, get_current_context, task
from airflow.timetables.interval import CronDataIntervalTimetable

from news_classifier.etl import (
    build_feature_table,
    extract_batch,
    load_batch,
    quality_check_batch,
    transform_batch,
    validate_batch,
)

DEFAULT_RAW_PATH = "/opt/airflow/data/raw/News_Category_Dataset_v3.json"


def _resolve_interval(context: dict[str, Any]) -> tuple[str, str]:
    """Дістає [start_date, end_date) як рядки 'YYYY-MM-DD' із контексту Airflow 3."""
    start_dt: datetime = context["data_interval_start"]
    end_dt: datetime = context["data_interval_end"]

    # Підстраховка: якщо ручний запуск через UI передав start == end,
    # беремо повний календарний місяць, у який потрапив start_dt.
    if end_dt <= start_dt:
        year, month = start_dt.year, start_dt.month
        start_month = datetime(year, month, 1, tzinfo=UTC)
        next_month = (
            datetime(year + 1, 1, 1, tzinfo=UTC)
            if month == 12
            else datetime(year, month + 1, 1, tzinfo=UTC)
        )
        return start_month.date().isoformat(), next_month.date().isoformat()

    return start_dt.date().isoformat(), end_dt.date().isoformat()


@dag(
    dag_id="news_etl_dag",
    description="Monthly idempotent ETL and feature  pipeline for HuffPost news dataset",
    schedule=CronDataIntervalTimetable("@monthly", timezone="UTC"),
    start_date=datetime(2012, 1, 1, tzinfo=UTC),
    end_date=datetime(2022, 10, 1, tzinfo=UTC),
    catchup=False,
    max_active_runs=1,
    tags=["lab2", "etl", "feast", "huffpost"],
)
def news_etl_pipeline() -> None:
    @task
    def extract() -> dict[str, str]:
        context = get_current_context()
        start_date, end_date = _resolve_interval(context)

        # Дозволяє передати інший файл через Trigger DAG w/ config
        # (дуже зручно для тесту «поганих» даних без псування сирого датасету).
        dag_run = context.get("dag_run")
        conf = (dag_run.conf or {}) if dag_run else {}
        input_path = conf.get("input_path", DEFAULT_RAW_PATH)

        extracted_path = extract_batch(
            start_date=start_date,
            finish_date=end_date,
            input_path=input_path,
        )
        return {
            "path": extracted_path,
            "start_date": start_date,
            "end_date": end_date,
        }

    @task
    def validate(payload: dict[str, str]) -> dict[str, str]:
        validate_batch(
            extracted_path=payload["path"],
            start_date=payload["start_date"],
            end_date=payload["end_date"],
        )
        return payload

    @task
    def transform(payload: dict[str, str]) -> dict[str, str]:
        transformed_path = transform_batch(
            validated_path=payload["path"],
            start_date=payload["start_date"],
            end_date=payload["end_date"],
        )
        return {
            "path": transformed_path,
            "start_date": payload["start_date"],
            "end_date": payload["end_date"],
        }

    @task
    def load(payload: dict[str, str]) -> dict[str, Any]:
        return load_batch(
            transformed_path=payload["path"],
            start_date=payload["start_date"],
            end_date=payload["end_date"],
        )

    @task
    def quality_check(load_stats: dict[str, Any]) -> dict[str, Any]:
        return quality_check_batch(load_stats=load_stats)

    @task
    def build_features(qc_stats: dict[str, Any]) -> dict[str, Any]:
        return build_feature_table(
            start_date=qc_stats["start_date"],
            end_date=qc_stats["end_date"],
            feature_version="v1",
        )

    # Побудова графа задач (послідовний ланцюжок)
    extracted = extract()
    validated = validate(extracted)
    transformed = transform(validated)
    loaded = load(transformed)
    checked = quality_check(loaded)
    build_features(checked)


news_etl_pipeline()
