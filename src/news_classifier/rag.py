"""Відтворюваний RAG-конвеєр (ingestion та query path) поверх PostgreSQL + pgvector."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from psycopg2.extras import execute_values
from sentence_transformers import SentenceTransformer
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from news_classifier.llm import LLMClient, LLMResponse, load_prompt, parse_category

DEFAULT_RAG_CONFIG_PATH = Path("configs/rag.yaml")


@dataclass(frozen=True)
class RAGConfig:
    """Єдине джерело параметрів для індексації та пошуку (configs/rag.yaml)."""

    split: str
    start_date: str
    end_date: str
    sample_size: int
    seed: int
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    embedding_dim: int
    batch_size: int
    normalize: bool
    table_name: str
    distance_metric: str
    top_k: int
    config_sha256: str


@dataclass(frozen=True)
class RetrievedChunk:
    """Один знайдений фрагмент тексту з векторного сховища."""

    chunk_id: str
    doc_id: str
    chunk_index: int
    article_date: str
    category: str
    headline: str
    short_description: str
    chunk_text: str
    similarity: float


@dataclass(frozen=True)
class RAGAnswer:
    """Повний результат шляху запиту (retrieved chunks + відповідь LLM)."""

    question: str
    answer: str
    is_valid_category: bool
    retrieved: list[RetrievedChunk]
    prompt_path: str
    prompt_sha256: str
    llm_response: LLMResponse


def load_rag_config(config_path: Path) -> RAGConfig:
    """Зчитує YAML-конфіг RAG та обчислює його SHA-256 хеш."""
    raw_bytes = config_path.read_bytes()
    cfg_hash = hashlib.sha256(raw_bytes).hexdigest()
    data = yaml.safe_load(raw_bytes.decode("utf-8"))

    return RAGConfig(
        split=str(data["corpus"]["split"]),
        start_date=str(data["corpus"]["start_date"]),
        end_date=str(data["corpus"]["end_date"]),
        sample_size=int(data["corpus"]["sample_size"]),
        seed=int(data["corpus"]["seed"]),
        chunk_size=int(data["chunking"]["chunk_size"]),
        chunk_overlap=int(data["chunking"]["chunk_overlap"]),
        embedding_model=str(data["embedding"]["model_name"]),
        embedding_dim=int(data["embedding"]["dimension"]),
        batch_size=int(data["embedding"]["batch_size"]),
        normalize=bool(data["embedding"]["normalize"]),
        table_name=str(data["vector_store"]["table_name"]),
        distance_metric=str(data["vector_store"]["distance_metric"]),
        top_k=int(data["retrieval"]["top_k"]),
        config_sha256=cfg_hash,
    )


def get_postgres_engine(project_root: Path, db_url: str | None = None) -> Engine:
    """Створює SQLAlchemy Engine для локального PostgreSQL (news_warehouse)."""
    from news_classifier.modeling import _resolve_host_db_url

    resolved = db_url or _resolve_host_db_url(project_root)
    if not resolved:
        raise RuntimeError(
            "Не знайдено параметри підключення до PostgreSQL. "
            "Перевірте наявність .env або змінної NEWS_DB_URL."
        )
    return create_engine(resolved, future=True)


def chunk_text(text_value: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Розбиває текст на перекривні фрагменти по межах слів."""
    cleaned = " ".join(text_value.split())
    if not cleaned:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size має бути додатним числом.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap має бути в межах [0, chunk_size).")

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    step = chunk_size - chunk_overlap
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            space_pos = cleaned.rfind(" ", start + step // 2, end)
            if space_pos > start:
                end = space_pos
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= text_len:
            break
        start = max(start + 1, end - chunk_overlap)

    return chunks


def select_corpus_documents(raw_data_path: Path, cfg: RAGConfig) -> pd.DataFrame:
    """Детерміновано відбирає корпус документів із Train (2012–2014) без витоку даних."""
    from news_classifier.modeling import load_cleaned_news, split_by_time

    raw_df = load_cleaned_news(raw_data_path)
    train_df, _, _ = split_by_time(raw_df)

    # Детерміноване сортування гарантує однакові doc_id незалежно від джерела (DB чи JSONL)
    sorted_df = train_df.sort_values(
        by=["article_date", "headline", "author_id", "category"],
        kind="mergesort",
    ).reset_index(drop=True)

    target_n = min(cfg.sample_size, len(sorted_df))
    rng = np.random.default_rng(cfg.seed)
    counts = sorted_df["category"].value_counts()
    quotas = (counts / len(sorted_df) * target_n).round().astype(int)
    if target_n >= len(counts):
        quotas = quotas.clip(lower=1)
    quotas = quotas.clip(upper=counts)

    diff = target_n - int(quotas.sum())
    if diff > 0:
        for cat in counts.index:
            if diff == 0:
                break
            avail = int(counts[cat] - quotas[cat])
            if avail > 0:
                add = min(avail, diff)
                quotas[cat] += add
                diff -= add
    elif diff < 0:
        min_keep = 1 if target_n >= len(counts) else 0
        for cat in quotas.sort_values(ascending=False).index:
            if diff == 0:
                break
            removable = int(quotas[cat] - min_keep)
            if removable > 0:
                sub = min(removable, -diff)
                quotas[cat] -= sub
                diff += sub

    parts: list[pd.DataFrame] = []
    for cat, q in quotas.items():
        if int(q) <= 0:
            continue
        group = sorted_df[sorted_df["category"] == cat]
        chosen = rng.choice(group.index.to_numpy(), size=int(q), replace=False)
        parts.append(sorted_df.loc[chosen])

    sampled = (
        pd.concat(parts, ignore_index=True)
        .sort_values(by=["article_date", "headline", "author_id", "category"], kind="mergesort")
        .reset_index(drop=True)
    )
    sampled["doc_id"] = [f"doc_{i:05d}" for i in range(len(sampled))]
    return sampled


def build_chunks_dataframe(docs_df: pd.DataFrame, cfg: RAGConfig) -> pd.DataFrame:
    """Формує таблицю чанків із метаданими батьківських документів."""
    rows: list[dict[str, Any]] = []
    for row in docs_df.itertuples(index=False):
        full_text = f"{row.headline}. {row.short_description}".strip(" .")
        pieces = chunk_text(
            full_text,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
        )
        for idx, piece in enumerate(pieces):
            rows.append(
                {
                    "chunk_id": f"{row.doc_id}_c{idx}",
                    "doc_id": row.doc_id,
                    "chunk_index": idx,
                    "article_date": row.article_date,
                    "category": row.category,
                    "headline": row.headline,
                    "short_description": row.short_description,
                    "chunk_text": piece,
                }
            )
    return pd.DataFrame(rows)


def _vector_to_pg_literal(vec: np.ndarray) -> str:
    """Серіалізує 1D-вектор у текстовий формат pgvector '[x1,x2,...]'."""
    return "[" + ",".join(f"{float(v):.6f}" for v in vec) + "]"


class EmbedderCache:
    """Кешує завантажену модель sentence-transformers між викликами в одному процесі."""

    _models: dict[str, SentenceTransformer] = {}

    @classmethod
    def get(cls, model_name: str) -> SentenceTransformer:
        if model_name not in cls._models:
            cls._models[model_name] = SentenceTransformer(model_name, device="cpu")
        return cls._models[model_name]


def encode_texts(texts: list[str], cfg: RAGConfig) -> np.ndarray:
    """Кодує список текстів у ембединги згідно з configs/rag.yaml."""
    model = EmbedderCache.get(cfg.embedding_model)
    embeddings = model.encode(
        texts,
        batch_size=cfg.batch_size,
        show_progress_bar=len(texts) >= 1000,
        convert_to_numpy=True,
        normalize_embeddings=cfg.normalize,
    )
    return np.asarray(embeddings, dtype=np.float32)


def ingest_corpus_to_pgvector(
    raw_data_path: Path,
    cfg: RAGConfig,
    engine: Engine,
) -> dict[str, Any]:
    """Ідемпотентно індексує корпус у PostgreSQL + pgvector."""
    docs_df = select_corpus_documents(raw_data_path, cfg)
    chunks_df = build_chunks_dataframe(docs_df, cfg)

    vectors = encode_texts(chunks_df["chunk_text"].tolist(), cfg)
    if vectors.shape[1] != cfg.embedding_dim:
        raise ValueError(
            f"Розмірність моделі ({vectors.shape[1]}) не збігається з "
            f"dimension={cfg.embedding_dim} у configs/rag.yaml."
        )

    table = cfg.table_name
    ddl_create = f"""
    CREATE EXTENSION IF NOT EXISTS vector;
    DROP TABLE IF EXISTS {table};
    CREATE TABLE {table} (
        chunk_id          TEXT PRIMARY KEY,
        doc_id            TEXT        NOT NULL,
        chunk_index       INTEGER     NOT NULL,
        article_date      DATE        NOT NULL,
        category          VARCHAR(64) NOT NULL,
        headline          TEXT        NOT NULL,
        short_description TEXT,
        chunk_text        TEXT        NOT NULL,
        embedding         vector({cfg.embedding_dim}) NOT NULL,
        config_sha256     VARCHAR(64) NOT NULL
    );
    """

    with engine.begin() as conn:
        conn.execute(text(ddl_create))

    records = [
        (
            row.chunk_id,
            row.doc_id,
            int(row.chunk_index),
            row.article_date,
            row.category,
            row.headline,
            row.short_description,
            row.chunk_text,
            _vector_to_pg_literal(vectors[idx]),
            cfg.config_sha256,
        )
        for idx, row in enumerate(chunks_df.itertuples(index=False))
    ]

    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            insert_sql = f"""
            INSERT INTO {table} (
                chunk_id, doc_id, chunk_index, article_date, category,
                headline, short_description, chunk_text, embedding, config_sha256
            ) VALUES %s
            """
            execute_values(
                cur,
                insert_sql,
                records,
                template="(%s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s)",
                page_size=1000,
            )
        raw_conn.commit()
    finally:
        raw_conn.close()

    with engine.begin() as conn:
        conn.execute(text(f"CREATE INDEX idx_{table}_doc_id ON {table} (doc_id);"))
        conn.execute(
            text(
                f"CREATE INDEX idx_{table}_hnsw ON {table} "
                "USING hnsw (embedding vector_cosine_ops);"
            )
        )
        doc_count = conn.execute(text(f"SELECT COUNT(DISTINCT doc_id) FROM {table};")).scalar_one()
        chunk_count = conn.execute(text(f"SELECT COUNT(*) FROM {table};")).scalar_one()

    return {
        "table_name": table,
        "embedding_model": cfg.embedding_model,
        "chunk_size": cfg.chunk_size,
        "chunk_overlap": cfg.chunk_overlap,
        "config_sha256": cfg.config_sha256,
        "document_count": int(doc_count),
        "chunk_count": int(chunk_count),
    }


def retrieve_top_k(
    query_text: str,
    cfg: RAGConfig,
    engine: Engine,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Повертає top-k найбільш схожих чанків із pgvector за косинусною відстанню."""
    k = top_k if top_k is not None else cfg.top_k
    q_vec = encode_texts([query_text], cfg)[0]
    q_literal = _vector_to_pg_literal(q_vec)

    sql = text(
        f"""
        SELECT
            chunk_id,
            doc_id,
            chunk_index,
            article_date,
            category,
            headline,
            short_description,
            chunk_text,
            1 - (embedding <=> CAST(:q_vec AS vector)) AS similarity
        FROM {cfg.table_name}
        ORDER BY embedding <=> CAST(:q_vec AS vector)
        LIMIT :top_k
        """
    )

    with engine.connect() as conn:
        rows = conn.execute(sql, {"q_vec": q_literal, "top_k": int(k)}).mappings().all()

    return [
        RetrievedChunk(
            chunk_id=str(r["chunk_id"]),
            doc_id=str(r["doc_id"]),
            chunk_index=int(r["chunk_index"]),
            article_date=str(r["article_date"]),
            category=str(r["category"]),
            headline=str(r["headline"]),
            short_description=str(r["short_description"] or ""),
            chunk_text=str(r["chunk_text"]),
            similarity=round(float(r["similarity"]), 4),
        )
        for r in rows
    ]


def format_retrieved_context(chunks: list[RetrievedChunk]) -> str:
    """Форматує знайдені фрагменти для підстановки в шаблон RAG-промпту."""
    lines: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        lines.append(
            f"[{idx}] (doc_id={ch.doc_id}, category={ch.category}, "
            f"similarity={ch.similarity:.3f}) {ch.chunk_text}"
        )
    return "\n".join(lines)


def answer_with_rag_classification(
    headline: str,
    short_description: str,
    allowed_categories: list[str],
    cfg: RAGConfig,
    engine: Engine,
    llm_client: LLMClient,
    prompt_path: Path,
    project_root: Path,
    top_k: int | None = None,
    temperature: float = 0.0,
    max_tokens: int = 16,
) -> RAGAnswer:
    """Повний Query Path: запит -> top-k із pgvector -> версіонований промпт -> LLM."""
    query_text = f"{headline}. {short_description}".strip(" .")
    retrieved = retrieve_top_k(query_text=query_text, cfg=cfg, engine=engine, top_k=top_k)
    context_block = format_retrieved_context(retrieved)

    prompt_template, prompt_sha256 = load_prompt(prompt_path)
    rel_prompt = prompt_path.resolve().relative_to(project_root.resolve()).as_posix()

    rendered = prompt_template.format(
        categories=", ".join(allowed_categories),
        retrieved_context=context_block,
        headline=headline,
        short_description=short_description or "(empty)",
    )
    llm_resp = llm_client.complete(
        user_prompt=rendered,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    pred_cat, is_valid = parse_category(llm_resp.content, allowed_categories)

    return RAGAnswer(
        question=query_text,
        answer=pred_cat,
        is_valid_category=is_valid,
        retrieved=retrieved,
        prompt_path=rel_prompt,
        prompt_sha256=prompt_sha256,
        llm_response=llm_resp,
    )


@dataclass(frozen=True)
class RAGQAResult:
    """Результат відповіді на запитання за знайденими фрагментами."""

    question: str
    answer: str
    retrieved: list[RetrievedChunk]
    prompt_path: str
    prompt_sha256: str
    llm_response: LLMResponse


@dataclass(frozen=True)
class JudgeResult:
    """Результат оцінки відповіді через LLM-as-a-judge (шкала 0..2 та 0..1)."""

    score_raw: int
    score_norm: float
    reason: str
    prompt_path: str
    prompt_sha256: str
    llm_response: LLMResponse


def answer_with_rag_qa(
    question: str,
    cfg: RAGConfig,
    engine: Engine,
    llm_client: LLMClient,
    prompt_path: Path,
    project_root: Path,
    top_k: int | None = None,
    temperature: float = 0.0,
    max_tokens: int = 128,
) -> RAGQAResult:
    """Виконує пошук top-k у pgvector та генерує відповідь на запитання за контекстом."""
    retrieved = retrieve_top_k(query_text=question, cfg=cfg, engine=engine, top_k=top_k)
    context_block = format_retrieved_context(retrieved)

    prompt_template, prompt_sha256 = load_prompt(prompt_path)
    rel_prompt = prompt_path.resolve().relative_to(project_root.resolve()).as_posix()

    rendered = prompt_template.format(
        retrieved_context=context_block,
        question=question,
    )
    llm_resp = llm_client.complete(
        user_prompt=rendered,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return RAGQAResult(
        question=question,
        answer=llm_resp.content.strip(),
        retrieved=retrieved,
        prompt_path=rel_prompt,
        prompt_sha256=prompt_sha256,
        llm_response=llm_resp,
    )


def judge_answer_with_llm(
    question: str,
    reference_answer: str,
    candidate_answer: str,
    llm_client: LLMClient,
    judge_prompt_path: Path,
    project_root: Path,
    temperature: float = 0.0,
    max_tokens: int = 64,
) -> JudgeResult:
    """Оцінює відповідь RAG відносно еталона за допомогою LLM-as-a-judge."""
    prompt_template, prompt_sha256 = load_prompt(judge_prompt_path)
    rel_prompt = judge_prompt_path.resolve().relative_to(project_root.resolve()).as_posix()

    rendered = prompt_template.format(
        question=question,
        reference_answer=reference_answer,
        candidate_answer=candidate_answer,
    )
    llm_resp = llm_client.complete(
        user_prompt=rendered,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    raw_text = llm_resp.content.strip()
    score_match = re.search(r"SCORE\s*:\s*([012])", raw_text, flags=re.IGNORECASE)
    if not score_match:
        score_match = re.search(r"\b([012])\b", raw_text)
    score_raw = int(score_match.group(1)) if score_match else 0

    reason_match = re.search(r"REASON\s*:\s*(.+)", raw_text, flags=re.IGNORECASE)
    reason = reason_match.group(1).strip() if reason_match else raw_text.splitlines()[-1].strip()

    return JudgeResult(
        score_raw=score_raw,
        score_norm=round(score_raw / 2.0, 4),
        reason=reason,
        prompt_path=rel_prompt,
        prompt_sha256=prompt_sha256,
        llm_response=llm_resp,
    )


def compute_retrieval_metrics(
    retrieved_doc_ids: list[str],
    relevant_doc_id: str,
) -> tuple[float, float]:
    """Обчислює (Hit@k, Reciprocal Rank) для одного запиту за списком знайдених doc_id."""
    seen: list[str] = []
    for doc_id in retrieved_doc_ids:
        if doc_id not in seen:
            seen.append(doc_id)

    for rank, doc_id in enumerate(seen, start=1):
        if doc_id == relevant_doc_id:
            return 1.0, round(1.0 / rank, 6)
    return 0.0, 0.0
