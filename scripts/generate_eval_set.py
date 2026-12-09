"""Генерація оцінювального набору перефразованих запитань із корпусу pgvector."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from news_classifier.llm import LLMClient  # noqa: E402
from news_classifier.rag import (  # noqa: E402
    DEFAULT_RAG_CONFIG_PATH,
    get_postgres_engine,
    load_rag_config,
)

DEFAULT_EVAL_OUT = PROJECT_ROOT / "data" / "eval" / "rag_eval_set.json"

GEN_PROMPT = """You are creating an evaluation dataset for semantic retrieval over news articles.
Given the news article below, write ONE paraphrased question and a concise
1-2 sentence reference answer.

Strict rules for the question:
- Ask about the event, concept, or finding by its properties and meaning.
- DO NOT copy exact phrases from the headline.
- DO NOT include unique proper names, celebrity names, company names,
  or rare words from the headline.
- The question must be answerable solely from the article text.

Article category: {category}
Headline: {headline}
Short description: {short_description}

Respond strictly in valid JSON with keys "question" and "reference_answer":
{{"question": "...", "reference_answer": "..."}}"""


def parse_args() -> argparse.Namespace:
    """Розбирає параметри генерації eval-набору."""
    parser = argparse.ArgumentParser(description="Generate paraphrased RAG evaluation set.")
    parser.add_argument("--num-questions", type=int, default=25, help="Кількість запитань.")
    parser.add_argument("--seed", type=int, default=42, help="Seed для детермінованого відбору.")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_EVAL_OUT,
        help="Шлях до вихідного JSON-файлу оцінювального набору.",
    )
    return parser.parse_args()


def _parse_json_pair(raw_text: str, fallback_headline: str, fallback_desc: str) -> tuple[str, str]:
    """Дістає question і reference_answer із відповіді LLM."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            q = str(obj.get("question", "")).strip()
            a = str(obj.get("reference_answer", "")).strip()
            if q and a:
                return q, a
        except json.JSONDecodeError:
            pass

    return (
        f"What did a news report describe regarding {fallback_desc[:80].rstrip('.')}?",
        f"{fallback_headline}. {fallback_desc}".strip(" ."),
    )


def main() -> None:
    """Вибирає 25 статей із різних рубрик у pgvector та генерує запитання."""
    args = parse_args()
    cfg = load_rag_config(PROJECT_ROOT / DEFAULT_RAG_CONFIG_PATH)
    engine = get_postgres_engine(PROJECT_ROOT)
    llm = LLMClient(project_root=PROJECT_ROOT)

    sql = text(
        f"""
        SELECT DISTINCT ON (doc_id)
            doc_id,
            chunk_id,
            category,
            headline,
            short_description
        FROM {cfg.table_name}
        WHERE chunk_index = 0
          AND LENGTH(COALESCE(short_description, '')) >= 60
        ORDER BY doc_id
        """
    )
    with engine.connect() as conn:
        df = pd.read_sql(sql, conn)

    if len(df) < args.num_questions:
        raise RuntimeError(
            f"У таблиці {cfg.table_name} недостатньо статей ({len(df)}). "
            "Спочатку виконайте 'make ingest'."
        )

    rng = np.random.default_rng(args.seed)
    categories = sorted(df["category"].unique().tolist())
    rng.shuffle(categories)

    selected_rows: list[pd.Series] = []
    used_doc_ids: set[str] = set()

    for cat in categories:
        if len(selected_rows) >= args.num_questions:
            break
        group = df[df["category"] == cat]
        pick = group.iloc[int(rng.integers(0, len(group)))]
        selected_rows.append(pick)
        used_doc_ids.add(str(pick["doc_id"]))

    if len(selected_rows) < args.num_questions:
        rest = df[~df["doc_id"].isin(used_doc_ids)]
        extra_idx = rng.choice(
            rest.index.to_numpy(),
            size=args.num_questions - len(selected_rows),
            replace=False,
        )
        for idx in extra_idx:
            selected_rows.append(rest.loc[idx])

    print(f"Генерація {len(selected_rows)} перефразованих запитань через {llm.model}...")
    llm.warmup()

    items: list[dict[str, str]] = []
    for idx, row in enumerate(selected_rows, start=1):
        prompt = GEN_PROMPT.format(
            category=row["category"],
            headline=row["headline"],
            short_description=row["short_description"],
        )
        resp = llm.complete(user_prompt=prompt, temperature=0.2, max_tokens=160)
        question, ref_answer = _parse_json_pair(
            resp.content,
            str(row["headline"]),
            str(row["short_description"]),
        )
        items.append(
            {
                "question_id": f"q_{idx:02d}",
                "relevant_doc_id": str(row["doc_id"]),
                "relevant_chunk_id": str(row["chunk_id"]),
                "category": str(row["category"]),
                "source_headline": str(row["headline"]),
                "question": question,
                "reference_answer": ref_answer,
            }
        )
        print(f"[{idx:>2}/{len(selected_rows)}] {row['doc_id']} ({row['category']}): {question}")

    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_by_model": llm.model,
        "corpus_table": cfg.table_name,
        "rag_config_sha256": cfg.config_sha256,
        "seed": args.seed,
        "num_questions": len(items),
        "questions": items,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nЗбережено {len(items)} запитань у {out_path.relative_to(PROJECT_ROOT).as_posix()}")
    print("ВАЖЛИВО: перегляньте згенеровані запитання у файлі перед запуском eval_rag.py!")


if __name__ == "__main__":
    main()
