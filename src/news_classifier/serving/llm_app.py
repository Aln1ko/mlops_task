"""Тонкий FastAPI LLM/RAG-сервіс (конфігурація та промпти з Lab 3, LLM поза кластером)."""

from __future__ import annotations

import asyncio
import logging
import os
import time
import urllib.request
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from news_classifier.llm import LLMClient, load_prompt
from news_classifier.rag import (
    EmbedderCache,
    RAGConfig,
    answer_with_rag_classification,
    answer_with_rag_qa,
    load_rag_config,
)

logger = logging.getLogger("news_classifier.llm_service")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

PROJECT_ROOT = Path(os.environ.get("APP_ROOT", Path(__file__).resolve().parents[3]))

# Метрики Prometheus
LLM_REQUESTS_TOTAL = Counter(
    "llm_service_requests_total",
    "Total HTTP requests handled by LLM/RAG service",
    ["endpoint", "status_code"],
)
LLM_REQUEST_LATENCY = Histogram(
    "llm_service_request_latency_seconds",
    "Request latency in seconds for LLM/RAG service",
    ["endpoint"],
    buckets=(0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0),
)
LLM_TOKENS_TOTAL = Counter(
    "llm_service_tokens_total",
    "Total LLM tokens consumed by direction",
    ["direction"],
)
LLM_SERVICE_READY = Gauge(
    "llm_service_ready",
    "1 if RAG config, prompts, embedder and dependencies are loaded, 0 otherwise",
)


@dataclass
class LLMServiceState:
    """Стан LLM/RAG-сервісу після завантаження конфігу, ембедера та перевірки бекенду."""

    ready: bool = False
    cfg: RAGConfig | None = None
    llm_client: LLMClient | None = None
    db_engine: Engine | None = None
    qa_prompt_path: Path = PROJECT_ROOT / "prompts" / "rag_qa.txt"
    classify_prompt_path: Path = PROJECT_ROOT / "prompts" / "rag_classify.txt"
    qa_prompt_sha256: str = ""
    classify_prompt_sha256: str = ""
    allowed_categories: list[str] = field(default_factory=list)
    load_error: str | None = "LLM service not initialized yet"


state = LLMServiceState()


class RAGQueryRequest(BaseModel):
    """Запит на відповідь по корпусу новин (RAG Q&A)."""

    question: str = Field(..., min_length=3, description="Запитання до бази новин")
    top_k: int | None = Field(default=None, ge=1, le=20)
    max_tokens: int = Field(default=128, ge=16, le=512)


class RAGClassifyRequest(BaseModel):
    """Запит на RAG-класифікацію нової статті."""

    headline: str = Field(..., min_length=1)
    short_description: str = Field(default="")
    top_k: int | None = Field(default=None, ge=1, le=20)


class ChunkItem(BaseModel):
    """Знайдений релевантний фрагмент із pgvector."""

    chunk_id: str
    doc_id: str
    category: str
    headline: str
    similarity: float
    chunk_text: str


class RAGQueryResponse(BaseModel):
    """Відповідь POST /query."""

    question: str
    answer: str
    model: str
    top_k: int
    config_sha256: str
    prompt_sha256: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    retrieved: list[ChunkItem]


class RAGClassifyResponse(BaseModel):
    """Відповідь POST /classify."""

    category: str
    is_valid_category: bool
    model: str
    top_k: int
    config_sha256: str
    prompt_sha256: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    retrieved: list[ChunkItem]


def _check_llm_backend(base_url: str, timeout_s: float = 3.0) -> None:
    """Перевіряє доступність зовнішнього OpenAI-сумісного сервера (Ollama / vLLM / API)."""
    models_url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(models_url, method="GET")
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        if resp.status >= 400:
            raise RuntimeError(f"LLM endpoint returned HTTP {resp.status}")


def _initialize_once() -> bool:
    """Завантажує configs/rag.yaml, промпти, ембедер та перевіряє pgvector + LLM API."""
    cfg_path = Path(os.environ.get("RAG_CONFIG_PATH", PROJECT_ROOT / "configs" / "rag.yaml"))
    qa_prompt = Path(os.environ.get("RAG_QA_PROMPT_PATH", PROJECT_ROOT / "prompts" / "rag_qa.txt"))
    cls_prompt = Path(
        os.environ.get("RAG_CLASSIFY_PROMPT_PATH", PROJECT_ROOT / "prompts" / "rag_classify.txt")
    )
    db_url = os.environ.get("NEWS_DB_URL", "").strip()
    require_llm_ping = os.environ.get("REQUIRE_LLM_PING", "true").lower() == "true"

    try:
        if not cfg_path.exists():
            raise FileNotFoundError(f"RAG config not found: {cfg_path}")
        if not qa_prompt.exists() or not cls_prompt.exists():
            raise FileNotFoundError("Prompt files are missing")
        if not db_url:
            raise RuntimeError("NEWS_DB_URL is not configured")

        cfg = load_rag_config(cfg_path)
        _, qa_sha = load_prompt(qa_prompt)
        _, cls_sha = load_prompt(cls_prompt)

        # Завантажуємо ембедер у пам'ять (до цього /health повертає 503)
        logger.info("Loading embedding model: %s ...", cfg.embedding_model)
        EmbedderCache.get(cfg.embedding_model)

        # Перевіряємо підключення до PostgreSQL + наявність таблиці pgvector
        engine = create_engine(db_url, future=True, pool_pre_ping=True)
        with engine.connect() as conn:
            chunk_cnt = conn.execute(text(f"SELECT COUNT(*) FROM {cfg.table_name}")).scalar_one()
            cats = (
                conn.execute(text(f"SELECT DISTINCT category FROM {cfg.table_name} ORDER BY 1"))
                .scalars()
                .all()
            )
        if int(chunk_cnt) == 0:
            raise RuntimeError(f"Vector table '{cfg.table_name}' is empty; run ingestion first.")

        llm_client = LLMClient(project_root=PROJECT_ROOT)
        if require_llm_ping:
            _check_llm_backend(llm_client.base_url)

        state.cfg = cfg
        state.qa_prompt_path = qa_prompt
        state.classify_prompt_path = cls_prompt
        state.qa_prompt_sha256 = qa_sha
        state.classify_prompt_sha256 = cls_sha
        state.db_engine = engine
        state.llm_client = llm_client
        state.allowed_categories = [str(c) for c in cats]
        state.load_error = None
        state.ready = True
        LLM_SERVICE_READY.set(1)
        logger.info(
            "LLM/RAG service ready: model=%s, top_k=%d, indexed_chunks=%d",
            llm_client.model,
            cfg.top_k,
            chunk_cnt,
        )
        return True
    except Exception as exc:
        state.ready = False
        state.load_error = f"LLM/RAG initialization failed: {exc}"
        LLM_SERVICE_READY.set(0)
        logger.error(state.load_error)
        return False


async def _background_initializer(retry_interval_s: float = 10.0) -> None:
    """Повторює ініціалізацію, якщо БД або зовнішній LLM-сервер ще піднімаються."""
    while not state.ready:
        await asyncio.sleep(retry_interval_s)
        await asyncio.to_thread(_initialize_once)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Життєвий цикл LLM/RAG-сервісу."""
    ok = await asyncio.to_thread(_initialize_once)
    init_task: asyncio.Task[None] | None = None
    if not ok:
        retry_s = float(os.environ.get("INIT_RETRY_SECONDS", "10"))
        if retry_s > 0:
            init_task = asyncio.create_task(_background_initializer(retry_s))

    try:
        yield
    finally:
        if init_task is not None and not init_task.done():
            init_task.cancel()
            with suppress(asyncio.CancelledError):
                await init_task
        if state.db_engine is not None:
            state.db_engine.dispose()


app = FastAPI(
    title="Dynamic News Classification — LLM/RAG Service",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> JSONResponse:
    """Ендпоїнт готовності: 503 до завантаження ембедера, конфігу, БД та перевірки LLM."""
    if not state.ready or state.cfg is None or state.llm_client is None:
        LLM_REQUESTS_TOTAL.labels(endpoint="/health", status_code="503").inc()
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "error": state.load_error},
        )

    LLM_REQUESTS_TOTAL.labels(endpoint="/health", status_code="200").inc()
    return JSONResponse(
        status_code=200,
        content={
            "status": "ready",
            "llm_model": state.llm_client.model,
            "llm_base_url": state.llm_client.base_url,
            "embedding_model": state.cfg.embedding_model,
            "default_top_k": state.cfg.top_k,
            "config_sha256": state.cfg.config_sha256[:12],
            "qa_prompt_sha256": state.qa_prompt_sha256[:12],
        },
    )


@app.get("/metrics")
def metrics() -> Response:
    """Ендпоїнт метрик у форматі Prometheus."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/query", response_model=RAGQueryResponse)
def query_rag(payload: RAGQueryRequest) -> RAGQueryResponse:
    """Відповідає на запитання за корпусом новин (pgvector + зовнішній LLM API)."""
    if not state.ready or state.cfg is None or state.db_engine is None or state.llm_client is None:
        LLM_REQUESTS_TOTAL.labels(endpoint="/query", status_code="503").inc()
        raise HTTPException(status_code=503, detail=state.load_error or "Service not ready")

    t0 = time.perf_counter()
    try:
        effective_k = payload.top_k if payload.top_k is not None else state.cfg.top_k
        res = answer_with_rag_qa(
            question=payload.question,
            cfg=state.cfg,
            engine=state.db_engine,
            llm_client=state.llm_client,
            prompt_path=state.qa_prompt_path,
            project_root=PROJECT_ROOT,
            top_k=effective_k,
            temperature=0.0,
            max_tokens=payload.max_tokens,
        )
        elapsed_s = time.perf_counter() - t0
        LLM_REQUESTS_TOTAL.labels(endpoint="/query", status_code="200").inc()
        LLM_REQUEST_LATENCY.labels(endpoint="/query").observe(elapsed_s)
        LLM_TOKENS_TOTAL.labels(direction="in").inc(res.llm_response.prompt_tokens)
        LLM_TOKENS_TOTAL.labels(direction="out").inc(res.llm_response.completion_tokens)

        return RAGQueryResponse(
            question=res.question,
            answer=res.answer,
            model=state.llm_client.model,
            top_k=effective_k,
            config_sha256=state.cfg.config_sha256,
            prompt_sha256=res.prompt_sha256,
            tokens_in=res.llm_response.prompt_tokens,
            tokens_out=res.llm_response.completion_tokens,
            latency_ms=round(elapsed_s * 1000.0, 2),
            retrieved=[
                ChunkItem(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    category=c.category,
                    headline=c.headline,
                    similarity=c.similarity,
                    chunk_text=c.chunk_text,
                )
                for c in res.retrieved
            ],
        )
    except Exception as exc:
        LLM_REQUESTS_TOTAL.labels(endpoint="/query", status_code="500").inc()
        logger.exception("RAG query failed")
        raise HTTPException(status_code=500, detail=f"RAG query error: {exc}") from exc


@app.post("/classify", response_model=RAGClassifyResponse)
def classify_rag(payload: RAGClassifyRequest) -> RAGClassifyResponse:
    """Класифікує статтю за допомогою RAG-контексту з pgvector та зовнішнього LLM API."""
    if not state.ready or state.cfg is None or state.db_engine is None or state.llm_client is None:
        LLM_REQUESTS_TOTAL.labels(endpoint="/classify", status_code="503").inc()
        raise HTTPException(status_code=503, detail=state.load_error or "Service not ready")

    t0 = time.perf_counter()
    try:
        effective_k = payload.top_k if payload.top_k is not None else state.cfg.top_k
        res = answer_with_rag_classification(
            headline=payload.headline,
            short_description=payload.short_description,
            allowed_categories=state.allowed_categories,
            cfg=state.cfg,
            engine=state.db_engine,
            llm_client=state.llm_client,
            prompt_path=state.classify_prompt_path,
            project_root=PROJECT_ROOT,
            top_k=effective_k,
        )
        elapsed_s = time.perf_counter() - t0
        LLM_REQUESTS_TOTAL.labels(endpoint="/classify", status_code="200").inc()
        LLM_REQUEST_LATENCY.labels(endpoint="/classify").observe(elapsed_s)
        LLM_TOKENS_TOTAL.labels(direction="in").inc(res.llm_response.prompt_tokens)
        LLM_TOKENS_TOTAL.labels(direction="out").inc(res.llm_response.completion_tokens)

        return RAGClassifyResponse(
            category=res.answer,
            is_valid_category=res.is_valid_category,
            model=state.llm_client.model,
            top_k=effective_k,
            config_sha256=state.cfg.config_sha256,
            prompt_sha256=res.prompt_sha256,
            tokens_in=res.llm_response.prompt_tokens,
            tokens_out=res.llm_response.completion_tokens,
            latency_ms=round(elapsed_s * 1000.0, 2),
            retrieved=[
                ChunkItem(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    category=c.category,
                    headline=c.headline,
                    similarity=c.similarity,
                    chunk_text=c.chunk_text,
                )
                for c in res.retrieved
            ],
        )
    except Exception as exc:
        LLM_REQUESTS_TOTAL.labels(endpoint="/classify", status_code="500").inc()
        logger.exception("RAG classification failed")
        raise HTTPException(status_code=500, detail=f"RAG classify error: {exc}") from exc
