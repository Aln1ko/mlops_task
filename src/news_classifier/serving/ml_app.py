"""FastAPI ML-сервіс класифікації новин (завантаження моделі з MLflow Model Registry)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse
from mlflow.tracking import MlflowClient
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

TEXT_COL = "full_text"
NUMERIC_COLS = [
    "headline_len_chars",
    "headline_word_count",
    "desc_word_count",
    "uppercase_ratio",
    "has_author",
    "day_of_week",
    "is_weekend",
    "author_articles_30d",
    "author_avg_headline_len_30d",
]
CATEGORICAL_COLS = ["author_top_category_90d"]

logger = logging.getLogger("news_classifier.ml_service")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

# Метрики Prometheus
REQUESTS_TOTAL = Counter(
    "ml_service_requests_total",
    "Total HTTP requests handled by ML service",
    ["endpoint", "status_code"],
)
REQUEST_LATENCY = Histogram(
    "ml_service_request_latency_seconds",
    "Request latency in seconds for ML service",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)
PREDICTIONS_TOTAL = Counter(
    "ml_service_predictions_total",
    "Predicted news categories count",
    ["category"],
)
PREDICTION_CONFIDENCE = Histogram(
    "ml_service_prediction_confidence",
    "Distribution of top-1 prediction confidence",
    buckets=(0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0),
)
MODEL_READY_GAUGE = Gauge(
    "ml_service_model_ready",
    "1 if model artifact is loaded from MLflow Registry, 0 otherwise",
)

_DDL_INFERENCE_LOGS = """
CREATE TABLE IF NOT EXISTS inference_logs (
    request_id                  TEXT PRIMARY KEY,
    timestamp                   TIMESTAMPTZ      NOT NULL,
    headline_len_chars          DOUBLE PRECISION NOT NULL,
    headline_word_count         DOUBLE PRECISION NOT NULL,
    desc_word_count             DOUBLE PRECISION NOT NULL,
    uppercase_ratio             DOUBLE PRECISION NOT NULL,
    has_author                  DOUBLE PRECISION NOT NULL,
    day_of_week                 DOUBLE PRECISION NOT NULL,
    is_weekend                  DOUBLE PRECISION NOT NULL,
    author_articles_30d         DOUBLE PRECISION NOT NULL,
    author_avg_headline_len_30d DOUBLE PRECISION NOT NULL,
    author_top_category_90d     VARCHAR(64)      NOT NULL,
    predicted_category          VARCHAR(64)      NOT NULL,
    confidence                  DOUBLE PRECISION NOT NULL,
    needs_manual_review         BOOLEAN          NOT NULL,
    model_version               VARCHAR(32)      NOT NULL,
    latency_ms                  DOUBLE PRECISION NOT NULL
);
"""


@dataclass
class MLServiceState:
    """Стан завантаженої моделі та підключень сервісу."""

    ready: bool = False
    model: Any = None
    model_name: str = "news-category-classifier"
    model_alias: str = "champion"
    model_version: str = "unknown"
    run_id: str = "unknown"
    load_error: str | None = "Model not loaded yet"
    db_engine: Engine | None = None
    default_avg_headline_len: float = 53.71
    confidence_threshold: float = 0.45
    log_file_path: Path | None = None


state = MLServiceState()


class PredictRequest(BaseModel):
    """Схема вхідного запиту POST /predict (розділ 4.1 design.md)."""

    headline: str = Field(..., min_length=1, description="Заголовок новинної статті")
    short_description: str = Field(default="", description="Короткий опис статті")
    authors: str = Field(default="", description="Автор або список авторів через кому")
    timestamp: str | None = Field(
        default=None,
        description="ISO дата/час надходження статті (за замовчуванням UTC now)",
    )
    # Опціональні перевизначення фіч (для офлайн-тестів або відтворення дрейфу)
    author_articles_30d: float | None = None
    author_avg_headline_len_30d: float | None = None
    author_top_category_90d: str | None = None
    headline_len_chars: float | None = None
    headline_word_count: float | None = None
    desc_word_count: float | None = None
    uppercase_ratio: float | None = None


class TopCategoryItem(BaseModel):
    """Один елемент рейтингу топ-k категорій."""

    category: str
    probability: float


class PredictResponse(BaseModel):
    """Схема відповіді POST /predict."""

    request_id: str
    category: str
    predicted_category: str
    confidence: float
    needs_manual_review: bool
    top_k: list[TopCategoryItem]
    model_version: str
    model_alias: str
    latency_ms: float


def _init_db_engine() -> Engine | None:
    """Ініціалізує підключення до PostgreSQL (для author_features та inference_logs)."""
    db_url = os.environ.get("NEWS_DB_URL", "").strip()
    if not db_url:
        return None
    try:
        engine = create_engine(
            db_url,
            future=True,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 3},
        )
        with engine.begin() as conn:
            conn.execute(text(_DDL_INFERENCE_LOGS))
        logger.info("Connected to PostgreSQL and ensured inference_logs table exists.")
        return engine
    except Exception as exc:
        logger.warning("PostgreSQL unavailable at startup (falling back to defaults): %s", exc)
        return None


def _ensure_db_engine() -> Engine | None:
    """Повертає активний Engine або повторно підключається до PostgreSQL,
    якщо БД піднялася пізніше."""
    if state.db_engine is None:
        state.db_engine = _init_db_engine()
    return state.db_engine


def _load_model_once() -> bool:
    """Намагається завантажити модель із MLflow Model Registry за аліасом."""
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    model_name = os.environ.get("MLFLOW_MODEL_NAME", "news-category-classifier").strip()
    model_alias = os.environ.get("MLFLOW_MODEL_ALIAS", "champion").strip()

    state.model_name = model_name
    state.model_alias = model_alias

    if not tracking_uri:
        state.ready = False
        state.model = None
        state.load_error = "MLFLOW_TRACKING_URI is not configured"
        MODEL_READY_GAUGE.set(0)
        return False

    try:
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)
        mv = client.get_model_version_by_alias(name=model_name, alias=model_alias)
        model_uri = f"models:/{model_name}@{model_alias}"

        logger.info(
            "Loading model '%s' (version=%s, run_id=%s) from %s ...",
            model_uri,
            mv.version,
            mv.run_id,
            tracking_uri,
        )
        loaded_model = mlflow.sklearn.load_model(model_uri)

        state.model = loaded_model
        state.model_version = str(mv.version)
        state.run_id = str(mv.run_id)
        state.load_error = None
        state.ready = True
        MODEL_READY_GAUGE.set(1)
        logger.info("Model loaded successfully: %s v%s", model_name, mv.version)
        return True
    except Exception as exc:
        state.ready = False
        state.model = None
        state.load_error = f"Failed to load {model_name}@{model_alias}: {exc}"
        MODEL_READY_GAUGE.set(0)
        logger.error(state.load_error)
        return False


async def _background_model_loader(retry_interval_s: float = 10.0) -> None:
    """Повторює спробу завантаження моделі, якщо на старті реєстр ще не готовий."""
    while not state.ready:
        await asyncio.sleep(retry_interval_s)
        await asyncio.to_thread(_load_model_once)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Життєвий цикл FastAPI: ініціалізація БД, логів та завантаження моделі з MLflow."""
    state.default_avg_headline_len = float(os.environ.get("DEFAULT_AVG_HEADLINE_LEN", "53.71"))
    state.confidence_threshold = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.45"))
    log_path = os.environ.get("INFERENCE_LOG_PATH", "").strip()
    state.log_file_path = Path(log_path) if log_path else None
    if state.log_file_path:
        state.log_file_path.parent.mkdir(parents=True, exist_ok=True)

    state.db_engine = _init_db_engine()
    loaded = await asyncio.to_thread(_load_model_once)

    loader_task: asyncio.Task[None] | None = None
    if not loaded:
        retry_s = float(os.environ.get("MODEL_LOAD_RETRY_SECONDS", "10"))
        if retry_s > 0:
            loader_task = asyncio.create_task(_background_model_loader(retry_s))

    try:
        yield
    finally:
        if loader_task is not None and not loader_task.done():
            loader_task.cancel()
            with suppress(asyncio.CancelledError):
                await loader_task
        if state.db_engine is not None:
            state.db_engine.dispose()


app = FastAPI(
    title="Dynamic News Classification — ML Service",
    version="1.0.0",
    lifespan=lifespan,
)


def _extract_first_author(raw_authors: str) -> str:
    cleaned = raw_authors.strip()
    if not cleaned:
        return "__unknown__"
    first = cleaned.split(",")[0].strip().lower()
    return first if first else "__unknown__"


def _lookup_author_features(author_id: str) -> tuple[float, float, str]:
    """Читає останні віконні ознаки автора з PostgreSQL або повертає значення за замовчуванням."""
    defaults = (0.0, state.default_avg_headline_len, "UNKNOWN")
    engine = _ensure_db_engine()
    if author_id == "__unknown__" or engine is None:
        return defaults
    try:
        sql = text(
            """
            SELECT author_articles_30d, author_avg_headline_len_30d, author_top_category_90d
            FROM author_features
            WHERE author_id = :author_id
            ORDER BY event_timestamp DESC
            LIMIT 1
            """
        )
        with engine.connect() as conn:
            row = conn.execute(sql, {"author_id": author_id}).mappings().first()
        if not row:
            return defaults
        return (
            float(row["author_articles_30d"]),
            float(row["author_avg_headline_len_30d"]),
            str(row["author_top_category_90d"]),
        )
    except Exception as exc:
        logger.debug("Author feature lookup failed for '%s': %s", author_id, exc)
        return defaults


def _build_feature_row(payload: PredictRequest) -> tuple[dict[str, Any], datetime]:
    """Обчислює всі ознаки для sklearn Pipeline у суворій відповідності до modeling.py."""
    headline = payload.headline.strip()
    short_desc = payload.short_description.strip()
    author_id = _extract_first_author(payload.authors)

    if payload.timestamp:
        ts = pd.to_datetime(payload.timestamp, utc=True).to_pydatetime()
    else:
        ts = datetime.now(tz=UTC)

    headline_len = (
        float(payload.headline_len_chars)
        if payload.headline_len_chars is not None
        else float(len(headline))
    )
    headline_words = (
        float(payload.headline_word_count)
        if payload.headline_word_count is not None
        else float(len(headline.split()))
    )
    desc_words = (
        float(payload.desc_word_count)
        if payload.desc_word_count is not None
        else float(len(short_desc.split()))
    )
    upper_count = sum(1 for ch in headline if "A" <= ch <= "Z")
    uppercase_ratio = (
        float(payload.uppercase_ratio)
        if payload.uppercase_ratio is not None
        else float(upper_count / max(len(headline), 1))
    )
    has_author = 0.0 if author_id == "__unknown__" else 1.0
    day_of_week = float(ts.weekday())
    is_weekend = 1.0 if ts.weekday() >= 5 else 0.0

    need_db_lookup = any(
        val is None
        for val in (
            payload.author_articles_30d,
            payload.author_avg_headline_len_30d,
            payload.author_top_category_90d,
        )
    )
    db_art_30d, db_avg_len, db_top_cat = (
        _lookup_author_features(author_id)
        if need_db_lookup
        else (0.0, state.default_avg_headline_len, "UNKNOWN")
    )

    row: dict[str, Any] = {
        TEXT_COL: f"{headline} {short_desc}".strip(),
        "headline_len_chars": headline_len,
        "headline_word_count": headline_words,
        "desc_word_count": desc_words,
        "uppercase_ratio": uppercase_ratio,
        "has_author": has_author,
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "author_articles_30d": (
            float(payload.author_articles_30d)
            if payload.author_articles_30d is not None
            else db_art_30d
        ),
        "author_avg_headline_len_30d": (
            float(payload.author_avg_headline_len_30d)
            if payload.author_avg_headline_len_30d is not None
            else db_avg_len
        ),
        "author_top_category_90d": (
            str(payload.author_top_category_90d)
            if payload.author_top_category_90d is not None
            else db_top_cat
        ),
    }
    return row, ts


def _log_inference(record: dict[str, Any]) -> None:
    """Записує обслужений запит у PostgreSQL (inference_logs) та/або JSONL-файл."""
    engine = _ensure_db_engine()
    if engine is not None:
        insert_sql = text(
            """
            INSERT INTO inference_logs (
                request_id, timestamp, headline_len_chars, headline_word_count,
                desc_word_count, uppercase_ratio, has_author, day_of_week,
                is_weekend, author_articles_30d, author_avg_headline_len_30d,
                author_top_category_90d, predicted_category, confidence,
                needs_manual_review, model_version, latency_ms
            ) VALUES (
                :request_id, :timestamp, :headline_len_chars, :headline_word_count,
                :desc_word_count, :uppercase_ratio, :has_author, :day_of_week,
                :is_weekend, :author_articles_30d, :author_avg_headline_len_30d,
                :author_top_category_90d, :predicted_category, :confidence,
                :needs_manual_review, :model_version, :latency_ms
            )
            """
        )
        try:
            with engine.begin() as conn:
                conn.execute(insert_sql, record)
        except Exception as exc:
            logger.warning("Failed to write inference log to PostgreSQL: %s", exc)

    if state.log_file_path is not None:
        try:
            serializable = dict(record)
            if isinstance(serializable["timestamp"], datetime):
                serializable["timestamp"] = serializable["timestamp"].isoformat()
            with state.log_file_path.open("a", encoding="utf-8") as f_obj:
                f_obj.write(json.dumps(serializable, ensure_ascii=False) + "\n")
        except Exception as exc:
            logger.warning("Failed to append inference log to file: %s", exc)


@app.get("/health")
def health() -> JSONResponse:
    """Ендпоїнт готовності: повертає 503, доки артефакт моделі не завантажено з MLflow."""
    if not state.ready or state.model is None:
        REQUESTS_TOTAL.labels(endpoint="/health", status_code="503").inc()
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "model_name": state.model_name,
                "model_alias": state.model_alias,
                "error": state.load_error,
            },
        )

    REQUESTS_TOTAL.labels(endpoint="/health", status_code="200").inc()
    return JSONResponse(
        status_code=200,
        content={
            "status": "ready",
            "model_name": state.model_name,
            "model_alias": state.model_alias,
            "model_version": state.model_version,
            "run_id": state.run_id,
        },
    )


@app.get("/metrics")
def metrics() -> Response:
    """Ендпоїнт метрик у форматі Prometheus."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Класифікує статтю, оновлює метрики та логує фічі й прогноз у поточне вікно дрейфу."""
    if not state.ready or state.model is None:
        REQUESTS_TOTAL.labels(endpoint="/predict", status_code="503").inc()
        raise HTTPException(status_code=503, detail=state.load_error or "Model not loaded")

    t0 = time.perf_counter()
    try:
        feature_row, ts = _build_feature_row(payload)
        feature_cols = [TEXT_COL, *NUMERIC_COLS, *CATEGORICAL_COLS]
        df_input = pd.DataFrame([{col: feature_row[col] for col in feature_cols}])

        probs = state.model.predict_proba(df_input)[0]
        classes = [str(c) for c in state.model.classes_]
        ranked = sorted(zip(classes, probs, strict=True), key=lambda x: x[1], reverse=True)

        top_cat, top_prob = ranked[0]
        confidence = round(float(top_prob), 4)
        needs_review = confidence < state.confidence_threshold
        returned_cat = "NEEDS_MANUAL_REVIEW" if needs_review else top_cat

        elapsed_s = time.perf_counter() - t0
        latency_ms = round(elapsed_s * 1000.0, 2)
        request_id = str(uuid.uuid4())

        top_k = [
            TopCategoryItem(category=cat, probability=round(float(prob), 4))
            for cat, prob in ranked[:3]
        ]

        log_record = {
            "request_id": request_id,
            "timestamp": ts,
            "headline_len_chars": feature_row["headline_len_chars"],
            "headline_word_count": feature_row["headline_word_count"],
            "desc_word_count": feature_row["desc_word_count"],
            "uppercase_ratio": feature_row["uppercase_ratio"],
            "has_author": feature_row["has_author"],
            "day_of_week": feature_row["day_of_week"],
            "is_weekend": feature_row["is_weekend"],
            "author_articles_30d": feature_row["author_articles_30d"],
            "author_avg_headline_len_30d": feature_row["author_avg_headline_len_30d"],
            "author_top_category_90d": feature_row["author_top_category_90d"],
            "predicted_category": top_cat,
            "confidence": confidence,
            "needs_manual_review": needs_review,
            "model_version": state.model_version,
            "latency_ms": latency_ms,
        }
        _log_inference(log_record)

        REQUESTS_TOTAL.labels(endpoint="/predict", status_code="200").inc()
        REQUEST_LATENCY.labels(endpoint="/predict").observe(elapsed_s)
        PREDICTIONS_TOTAL.labels(category=top_cat).inc()
        PREDICTION_CONFIDENCE.observe(confidence)

        return PredictResponse(
            request_id=request_id,
            category=returned_cat,
            predicted_category=top_cat,
            confidence=confidence,
            needs_manual_review=needs_review,
            top_k=top_k,
            model_version=state.model_version,
            model_alias=state.model_alias,
            latency_ms=latency_ms,
        )
    except HTTPException:
        raise
    except Exception as exc:
        REQUESTS_TOTAL.labels(endpoint="/predict", status_code="500").inc()
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}") from exc
