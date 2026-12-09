"""CLI-скрипт індексації корпусу новин HuffPost у PostgreSQL (pgvector)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from news_classifier.rag import (  # noqa: E402
    DEFAULT_RAG_CONFIG_PATH,
    get_postgres_engine,
    ingest_corpus_to_pgvector,
    load_rag_config,
)

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "News_Category_Dataset_v3.json"


def parse_args() -> argparse.Namespace:
    """Розбирає параметри індексації."""
    parser = argparse.ArgumentParser(description="Ingest news corpus into pgvector.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / DEFAULT_RAG_CONFIG_PATH,
        help="Шлях до єдиного конфіг-файлу RAG (configs/rag.yaml).",
    )
    return parser.parse_args()


def main() -> None:
    """Запускає повну ідемпотентну індексацію корпусу."""
    args = parse_args()
    cfg = load_rag_config(args.config.resolve())
    engine = get_postgres_engine(PROJECT_ROOT)

    print(f"RAG Config:      {args.config} (sha256={cfg.config_sha256[:12]}...)")
    print(f"Embedding Model: {cfg.embedding_model} (dim={cfg.embedding_dim})")
    print(f"Chunking:        chunk_size={cfg.chunk_size}, overlap={cfg.chunk_overlap}")
    print(f"Target Corpus:   {cfg.sample_size} docs from {cfg.split} (seed={cfg.seed})")

    stats = ingest_corpus_to_pgvector(
        raw_data_path=RAW_DATA_PATH,
        cfg=cfg,
        engine=engine,
    )

    print("\n=== Індексацію pgvector завершено ===")
    print(f"Table name:         {stats['table_name']}")
    print(f"Indexed documents:  {stats['document_count']}")
    print(f"Indexed chunks:     {stats['chunk_count']}")


if __name__ == "__main__":
    main()
