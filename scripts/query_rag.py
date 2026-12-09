"""Демонстраційний скрипт для перевірки одного запиту по RAG-конвеєру."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from news_classifier.llm import LLMClient  # noqa: E402
from news_classifier.modeling import load_cleaned_news, split_by_time  # noqa: E402
from news_classifier.rag import (  # noqa: E402
    DEFAULT_RAG_CONFIG_PATH,
    answer_with_rag_classification,
    get_postgres_engine,
    load_rag_config,
)

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "News_Category_Dataset_v3.json"
DEFAULT_RAG_PROMPT = PROJECT_ROOT / "prompts" / "rag_classify.txt"


def parse_args() -> argparse.Namespace:
    """Розбирає параметри тестового RAG-запиту."""
    parser = argparse.ArgumentParser(description="Run a single RAG query.")
    parser.add_argument(
        "--headline",
        type=str,
        default="New Study Links Morning Meditation to Lower Cortisol Levels",
        help="Заголовок тестової статті або запит.",
    )
    parser.add_argument(
        "--description",
        type=str,
        default="Researchers found ten minutes of mindfulness reduced daily stress markers.",
        help="Короткий опис статті.",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Кількість фрагментів top-k.")
    return parser.parse_args()


def main() -> None:
    """Виконує пошук у pgvector і генерує відповідь через LLM."""
    args = parse_args()
    cfg = load_rag_config(PROJECT_ROOT / DEFAULT_RAG_CONFIG_PATH)
    engine = get_postgres_engine(PROJECT_ROOT)
    llm = LLMClient(project_root=PROJECT_ROOT)

    raw_df = load_cleaned_news(RAW_DATA_PATH)
    train_df, _, _ = split_by_time(raw_df)
    allowed_categories = sorted(train_df["category"].unique().tolist())

    res = answer_with_rag_classification(
        headline=args.headline,
        short_description=args.description,
        allowed_categories=allowed_categories,
        cfg=cfg,
        engine=engine,
        llm_client=llm,
        prompt_path=DEFAULT_RAG_PROMPT,
        project_root=PROJECT_ROOT,
        top_k=args.top_k,
    )

    print(f"Query:          {res.question}")
    print(f"Prompt:         {res.prompt_path} (sha256={res.prompt_sha256[:12]}...)")
    print("\n=== Top-K знайдених фрагментів із pgvector ===")
    for rank, item in enumerate(res.retrieved, start=1):
        print(
            f"{rank}. [{item.chunk_id}] ({item.category}, sim={item.similarity:.4f}) "
            f"{item.chunk_text}"
        )

    print("\n=== Відповідь LLM ===")
    print(f"Predicted category: {res.answer} (valid={res.is_valid_category})")
    print(
        f"Tokens (in/out):    {res.llm_response.prompt_tokens} / "
        f"{res.llm_response.completion_tokens} | "
        f"Latency: {res.llm_response.latency_ms:.1f} мс"
    )


if __name__ == "__main__":
    main()
