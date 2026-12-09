"""Оцінювання RAG-пошуку (Hit Rate, MRR) та якості відповідей (LLM-as-a-judge).

Проганяє оцінювальний набір на кількох значеннях top_k (1, 3, 5, 10), логує
кожен запуск у MLflow (з хешами промптів, конфігу, токенами та затримками p50/p95)
і виводить готову Markdown-таблицю для README.md та docs/design.md (розділ 7.2).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import mlflow
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from news_classifier.llm import LLMClient, load_prompt, summarize_latencies  # noqa: E402
from news_classifier.rag import (  # noqa: E402
    DEFAULT_RAG_CONFIG_PATH,
    answer_with_rag_qa,
    compute_retrieval_metrics,
    get_postgres_engine,
    judge_answer_with_llm,
    load_rag_config,
)
from news_classifier.tracking import (  # noqa: E402
    DEFAULT_EXPERIMENT_NAME,
    configure_mlflow_env,
    get_dvc_data_hash,
    get_git_lineage,
)

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "News_Category_Dataset_v3.json"
DEFAULT_EVAL_PATH = PROJECT_ROOT / "data" / "eval" / "rag_eval_set.json"
DEFAULT_QA_PROMPT = PROJECT_ROOT / "prompts" / "rag_qa.txt"
DEFAULT_JUDGE_PROMPT = PROJECT_ROOT / "prompts" / "llm_judge.txt"
OUT_REPORT_PATH = PROJECT_ROOT / "data" / "processed" / "rag_eval_summary.json"


def parse_args() -> argparse.Namespace:
    """Розбирає параметри оцінювання RAG."""
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval and answer quality.")
    parser.add_argument(
        "--eval-set",
        type=Path,
        default=DEFAULT_EVAL_PATH,
        help="Шлях до JSON-файлу оцінювального набору.",
    )
    parser.add_argument(
        "--top-k-values",
        type=int,
        nargs="+",
        default=[1, 3, 5, 10],
        help="Список значень top-k для порівняння.",
    )
    parser.add_argument(
        "--qa-prompt",
        type=Path,
        default=DEFAULT_QA_PROMPT,
        help="Шлях до версіонованого промпту RAG Q&A.",
    )
    parser.add_argument(
        "--judge-prompt",
        type=Path,
        default=DEFAULT_JUDGE_PROMPT,
        help="Шлях до версіонованого промпту LLM-as-a-judge.",
    )
    return parser.parse_args()


def main() -> None:
    """Виконує серію запусків оцінювання RAG і логує результати в MLflow."""
    args = parse_args()
    config_path = (PROJECT_ROOT / DEFAULT_RAG_CONFIG_PATH).resolve()
    eval_path = args.eval_set.resolve()
    qa_prompt_path = args.qa_prompt.resolve()
    judge_prompt_path = args.judge_prompt.resolve()

    cfg = load_rag_config(config_path)
    engine = get_postgres_engine(PROJECT_ROOT)
    llm = LLMClient(project_root=PROJECT_ROOT)

    eval_bytes = eval_path.read_bytes()
    eval_sha256 = hashlib.sha256(eval_bytes).hexdigest()
    eval_payload = json.loads(eval_bytes.decode("utf-8"))
    questions: list[dict[str, Any]] = eval_payload["questions"]
    if len(questions) < 10:
        raise ValueError("Для коректного вимірювання p50/p95 потрібно щонайменше 10 запитань.")

    _, qa_prompt_sha = load_prompt(qa_prompt_path)
    _, judge_prompt_sha = load_prompt(judge_prompt_path)

    tracking_uri = configure_mlflow_env(PROJECT_ROOT)
    mlflow.set_experiment(DEFAULT_EXPERIMENT_NAME)
    dvc_hash = get_dvc_data_hash(RAW_DATA_PATH)
    git_sha, is_dirty = get_git_lineage(PROJECT_ROOT)

    is_local = "localhost" in llm.base_url or "127.0.0.1" in llm.base_url
    cost_usd = 0.0 if is_local else -1.0

    print(f"MLflow Tracking URI: {tracking_uri}")
    print(f"Eval Set:            {eval_path.name} ({len(questions)} запитань)")
    print(f"QA Prompt SHA-256:   {qa_prompt_sha[:12]}...")
    print(f"Judge Prompt SHA:    {judge_prompt_sha[:12]}...")
    print(f"Top-K sweep:         {args.top_k_values}")

    sweep_results: list[dict[str, Any]] = []

    for k in args.top_k_values:
        print(f"\n=== Оцінювання RAG при top_k = {k} ===")
        # Прогрів моделі стороннім коротким запитом, щоб запит #1 мав холодний префікс Q&A
        warmup_ms = llm.warmup()

        hits: list[float] = []
        rrs: list[float] = []
        judge_scores_norm: list[float] = []
        judge_scores_raw: list[int] = []
        qa_latencies: list[float] = []
        qa_tokens_in: list[int] = []
        qa_tokens_out: list[int] = []
        judge_tokens_in: list[int] = []
        judge_tokens_out: list[int] = []
        details: list[dict[str, Any]] = []

        for idx, item in enumerate(questions, start=1):
            q_text = str(item["question"])
            rel_doc = str(item["relevant_doc_id"])
            ref_ans = str(item["reference_answer"])

            qa_res = answer_with_rag_qa(
                question=q_text,
                cfg=cfg,
                engine=engine,
                llm_client=llm,
                prompt_path=qa_prompt_path,
                project_root=PROJECT_ROOT,
                top_k=int(k),
                temperature=0.0,
                max_tokens=128,
            )
            retrieved_docs = [c.doc_id for c in qa_res.retrieved]
            hit_val, rr_val = compute_retrieval_metrics(retrieved_docs, rel_doc)

            judge_res = judge_answer_with_llm(
                question=q_text,
                reference_answer=ref_ans,
                candidate_answer=qa_res.answer,
                llm_client=llm,
                judge_prompt_path=judge_prompt_path,
                project_root=PROJECT_ROOT,
                temperature=0.0,
                max_tokens=64,
            )

            hits.append(hit_val)
            rrs.append(rr_val)
            judge_scores_norm.append(judge_res.score_norm)
            judge_scores_raw.append(judge_res.score_raw)
            qa_latencies.append(qa_res.llm_response.latency_ms)
            qa_tokens_in.append(qa_res.llm_response.prompt_tokens)
            qa_tokens_out.append(qa_res.llm_response.completion_tokens)
            judge_tokens_in.append(judge_res.llm_response.prompt_tokens)
            judge_tokens_out.append(judge_res.llm_response.completion_tokens)

            details.append(
                {
                    "question_id": item["question_id"],
                    "relevant_doc_id": rel_doc,
                    "retrieved_doc_ids": retrieved_docs,
                    "hit": hit_val,
                    "reciprocal_rank": rr_val,
                    "question": q_text,
                    "reference_answer": ref_ans,
                    "candidate_answer": qa_res.answer,
                    "judge_score_raw": judge_res.score_raw,
                    "judge_score_norm": judge_res.score_norm,
                    "judge_reason": judge_res.reason,
                    "qa_latency_ms": round(qa_res.llm_response.latency_ms, 2),
                }
            )

            if idx == 1 or idx % 5 == 0 or idx == len(questions):
                print(
                    f"  [{idx:>2}/{len(questions)}] Hit={int(hit_val)} | RR={rr_val:.2f} | "
                    f"Judge={judge_res.score_raw}/2 | "
                    f"latency={qa_res.llm_response.latency_ms:.1f} мс"
                )

        hit_rate = round(float(np.mean(hits)), 4)
        mrr = round(float(np.mean(rrs)), 4)
        answer_score = round(float(np.mean(judge_scores_norm)), 4)
        answer_score_raw_avg = round(float(np.mean(judge_scores_raw)), 4)
        lat_stats = summarize_latencies(qa_latencies)

        tokens_in_total = int(sum(qa_tokens_in))
        tokens_out_total = int(sum(qa_tokens_out))
        tokens_in_avg = round(tokens_in_total / len(questions), 2)
        tokens_out_avg = round(tokens_out_total / len(questions), 2)

        run_name = f"rag-eval-k{k}-{cfg.embedding_model.split('/')[-1]}-{qa_prompt_sha[:8]}"
        run_report = {
            "run_name": run_name,
            "top_k": int(k),
            "hit_rate": hit_rate,
            "mrr": mrr,
            "answer_score": answer_score,
            "answer_score_raw_avg": answer_score_raw_avg,
            "tokens_in_total": tokens_in_total,
            "tokens_out_total": tokens_out_total,
            "tokens_in_avg": tokens_in_avg,
            "tokens_out_avg": tokens_out_avg,
            "judge_tokens_in_total": int(sum(judge_tokens_in)),
            "judge_tokens_out_total": int(sum(judge_tokens_out)),
            "cost_usd": cost_usd,
            **lat_stats,
            "details": details,
        }

        OUT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_REPORT_PATH.write_text(
            json.dumps(run_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(
                {
                    "model_type": "RAG_QA",
                    "model_id": llm.model,
                    "inference_base_url": llm.base_url,
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "retrieval_enabled": True,
                    "top_k": int(k),
                    "chunk_size": cfg.chunk_size,
                    "chunk_overlap": cfg.chunk_overlap,
                    "embedding_model": cfg.embedding_model,
                    "vector_table": cfg.table_name,
                    "rag_config_sha256": cfg.config_sha256,
                    "qa_prompt_path": qa_prompt_path.relative_to(PROJECT_ROOT).as_posix(),
                    "qa_prompt_sha256": qa_prompt_sha,
                    "judge_prompt_path": judge_prompt_path.relative_to(PROJECT_ROOT).as_posix(),
                    "judge_prompt_sha256": judge_prompt_sha,
                    "eval_set_sha256": eval_sha256,
                    "eval_num_questions": len(questions),
                    "dvc_data_hash": dvc_hash,
                    "git_commit_sha": git_sha,
                }
            )
            mlflow.log_metrics(
                {
                    "hit_rate": hit_rate,
                    "mrr": mrr,
                    "answer_score": answer_score,
                    "answer_score_raw_avg": answer_score_raw_avg,
                    "tokens_in_total": tokens_in_total,
                    "tokens_out_total": tokens_out_total,
                    "tokens_in_avg": tokens_in_avg,
                    "tokens_out_avg": tokens_out_avg,
                    "judge_tokens_in_total": int(sum(judge_tokens_in)),
                    "judge_tokens_out_total": int(sum(judge_tokens_out)),
                    "cost_usd": cost_usd,
                    "warmup_load_ms": round(warmup_ms, 2),
                    **lat_stats,
                }
            )
            mlflow.set_tags(
                {
                    "lab": "lab-3",
                    "run_type": "rag_eval",
                    "top_k": str(k),
                    "qa_prompt_sha256": qa_prompt_sha,
                    "judge_prompt_sha256": judge_prompt_sha,
                    "dvc_data_hash": dvc_hash,
                    "git_commit_sha": git_sha,
                    "git_dirty": str(is_dirty).lower(),
                }
            )
            mlflow.log_artifact(str(qa_prompt_path), artifact_path="prompts")
            mlflow.log_artifact(str(judge_prompt_path), artifact_path="prompts")
            mlflow.log_artifact(str(config_path), artifact_path="configs")
            mlflow.log_artifact(str(eval_path), artifact_path="eval")
            mlflow.log_artifact(str(OUT_REPORT_PATH), artifact_path="reports")

            run_report["run_id"] = run.info.run_id
            sweep_results.append(run_report)

    print("\n=== Зведена таблиця результатів RAG (для README.md та docs/design.md 7.2) ===")
    print(
        "| `top_k` | Hit Rate@k | MRR@k | Answer Score (0..1) | "
        "Avg Tokens (in / out) | Latency p50 (мс) | Latency p95 (мс) |"
    )
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in sweep_results:
        print(
            f"| {r['top_k']} | {r['hit_rate']:.4f} | {r['mrr']:.4f} | "
            f"{r['answer_score']:.4f} | {r['tokens_in_avg']:.1f} / {r['tokens_out_avg']:.1f} | "
            f"{r['latency_p50_ms']:.2f} | {r['latency_p95_ms']:.2f} |"
        )


if __name__ == "__main__":
    main()
