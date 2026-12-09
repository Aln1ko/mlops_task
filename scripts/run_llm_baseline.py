"""Запуск zero-shot LLM-бейзлайну класифікації новин із трекінгом у MLflow.

Логує в той самий експеримент MLflow, що й Lab 2 ('news-category-classification'):
- ідентифікатор моделі, параметри генерації, файл промпту та його SHA-256 хеш;
- метрики якості (test_macro_f1, test_weighted_f1, test_accuracy);
- токени (in/out), час обчислень, вартість та затримки (cold, p50, p95).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from news_classifier.llm import (  # noqa: E402
    LLMClient,
    load_prompt,
    parse_category,
    summarize_latencies,
)
from news_classifier.modeling import (  # noqa: E402
    evaluate_predictions,
    load_cleaned_news,
    split_by_time,
)
from news_classifier.tracking import (  # noqa: E402
    DEFAULT_EXPERIMENT_NAME,
    configure_mlflow_env,
    get_dvc_data_hash,
    get_git_lineage,
)

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "News_Category_Dataset_v3.json"
DEFAULT_PROMPT_PATH = PROJECT_ROOT / "prompts" / "baseline_classify.txt"
OUT_SUMMARY_PATH = PROJECT_ROOT / "data" / "processed" / "llm_baseline_summary.json"


def parse_args() -> argparse.Namespace:
    """Розбирає параметри запуску LLM-бейзлайну."""
    parser = argparse.ArgumentParser(description="Zero-shot LLM baseline logged to MLflow.")
    parser.add_argument(
        "--prompt-path",
        type=Path,
        default=DEFAULT_PROMPT_PATH,
        help="Шлях до версіонованого файлу промпту.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=150,
        help="Кількість статей зі зрізу Test (2016) для оцінки (мінімум 10).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Фіксований seed для відтворюваної стратифікованої вибірки.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Температура генерації LLM.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16,
        help="Максимальна кількість вихідних токенів.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Перевизначення LLM_MODEL із .env.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="",
        help="Необов'язкова назва запуску в MLflow.",
    )
    return parser.parse_args()


def sample_stratified(df: pd.DataFrame, sample_size: int, seed: int = 42) -> pd.DataFrame:
    """Формує детерміновану стратифіковану підвибірку фіксованого розміру."""
    if sample_size >= len(df):
        return df.reset_index(drop=True)

    rng = np.random.default_rng(seed)
    counts = df["category"].value_counts()
    quotas = (counts / len(df) * sample_size).round().astype(int)

    if sample_size >= len(counts):
        quotas = quotas.clip(lower=1)
    quotas = quotas.clip(upper=counts)

    diff = sample_size - int(quotas.sum())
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
        min_keep = 1 if sample_size >= len(counts) else 0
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
        group = df[df["category"] == cat]
        chosen_idx = rng.choice(group.index.to_numpy(), size=int(q), replace=False)
        parts.append(df.loc[chosen_idx])

    sampled = pd.concat(parts, ignore_index=True)
    return sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main() -> None:
    """Виконує оцінку LLM-бейзлайну та логує результати в MLflow."""
    args = parse_args()
    if args.sample_size < 10:
        raise ValueError("Для розрахунку p50/p95 потрібно щонайменше 10 викликів (--sample-size).")

    tracking_uri = configure_mlflow_env(PROJECT_ROOT)
    mlflow.set_experiment(DEFAULT_EXPERIMENT_NAME)

    prompt_path = args.prompt_path.resolve()
    prompt_template, prompt_sha256 = load_prompt(prompt_path)
    rel_prompt_path = prompt_path.relative_to(PROJECT_ROOT).as_posix()

    dvc_hash = get_dvc_data_hash(RAW_DATA_PATH)
    git_sha, is_dirty = get_git_lineage(PROJECT_ROOT)

    client = LLMClient(project_root=PROJECT_ROOT, model=args.model)
    print(f"MLflow Tracking URI: {tracking_uri}")
    print(f"LLM Endpoint:        {client.base_url} | Model: {client.model}")
    print(f"Prompt:              {rel_prompt_path} (sha256={prompt_sha256[:12]}...)")

    print("1. Завантаження даних та вибірка з Test (2016)...")
    raw_df = load_cleaned_news(RAW_DATA_PATH)
    train_df, _, test_df = split_by_time(raw_df)

    # Перелік категорій береться виключно з Train (без витоку з Test)
    allowed_categories = sorted(train_df["category"].unique().tolist())
    categories_str = ", ".join(allowed_categories)

    eval_df = sample_stratified(test_df, sample_size=args.sample_size, seed=args.seed)
    print(
        f"   Оцінювальна підвибірка: {len(eval_df)} статей із {len(test_df)} "
        f"({eval_df['category'].nunique()} унікальних рубрик)."
    )

    print("2. Прогрів завантаження моделі у VRAM (окремий короткий промпт)...")
    warmup_ms = client.warmup()
    print(f"   Warmup завершено за {warmup_ms:.1f} мс.")

    print(f"3. Запуск класифікації на {len(eval_df)} статтях (виклик #1 — холодний префікс)...")
    preds: list[str] = []
    valid_flags: list[bool] = []
    latencies_ms: list[float] = []
    prompt_tokens_list: list[int] = []
    completion_tokens_list: list[int] = []
    records: list[dict[str, object]] = []

    for idx, row in eval_df.iterrows():
        rendered_prompt = prompt_template.format(
            categories=categories_str,
            headline=row["headline"],
            short_description=row["short_description"] or "(empty)",
        )
        resp = client.complete(
            user_prompt=rendered_prompt,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        pred_cat, is_valid = parse_category(resp.content, allowed_categories)

        preds.append(pred_cat)
        valid_flags.append(is_valid)
        latencies_ms.append(resp.latency_ms)
        prompt_tokens_list.append(resp.prompt_tokens)
        completion_tokens_list.append(resp.completion_tokens)
        records.append(
            {
                "index": int(idx),
                "headline": row["headline"],
                "true_category": row["category"],
                "pred_category": pred_cat,
                "raw_output": resp.content,
                "is_valid": is_valid,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "latency_ms": round(resp.latency_ms, 2),
            }
        )

        done = int(idx) + 1
        if done == 1 or done % 25 == 0 or done == len(eval_df):
            print(
                f"   [{done:>3}/{len(eval_df)}] latency={resp.latency_ms:.1f} мс | "
                f"true={row['category']} -> pred={pred_cat}"
            )

    y_true = eval_df["category"]
    y_pred = np.array(preds, dtype=object)
    cls_metrics = evaluate_predictions(y_true, y_pred)
    lat_stats = summarize_latencies(latencies_ms)

    invalid_rate = round(1.0 - (sum(valid_flags) / len(valid_flags)), 4)
    tokens_in_total = int(sum(prompt_tokens_list))
    tokens_out_total = int(sum(completion_tokens_list))
    tokens_in_avg = round(tokens_in_total / len(eval_df), 2)
    tokens_out_avg = round(tokens_out_total / len(eval_df), 2)

    is_local = "localhost" in client.base_url or "127.0.0.1" in client.base_url
    cost_usd = 0.0 if is_local else -1.0

    run_name = (
        args.run_name
        or f"llm-baseline-{client.model.replace(':', '-')}-n{len(eval_df)}-{prompt_sha256[:8]}"
    )

    OUT_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "run_name": run_name,
        "model_id": client.model,
        "base_url": client.base_url,
        "prompt_path": rel_prompt_path,
        "prompt_sha256": prompt_sha256,
        "eval_sample_size": len(eval_df),
        "eval_seed": args.seed,
        "metrics": {
            "test_macro_f1": cls_metrics["macro_f1"],
            "test_weighted_f1": cls_metrics["weighted_f1"],
            "test_accuracy": cls_metrics["accuracy"],
            "invalid_label_rate": invalid_rate,
            "tokens_in_total": tokens_in_total,
            "tokens_out_total": tokens_out_total,
            "tokens_in_avg": tokens_in_avg,
            "tokens_out_avg": tokens_out_avg,
            "cost_usd": cost_usd,
            **lat_stats,
        },
        "sample_predictions": records,
    }
    OUT_SUMMARY_PATH.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                "model_type": "LLM_ZeroShot",
                "model_id": client.model,
                "inference_base_url": client.base_url,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "reasoning_effort": client.reasoning_effort or "default",
                "retrieval_enabled": False,
                "top_k": 0,
                "prompt_path": rel_prompt_path,
                "prompt_sha256": prompt_sha256,
                "eval_split": "test_2016_stratified",
                "eval_sample_size": len(eval_df),
                "eval_seed": args.seed,
                "dvc_data_hash": dvc_hash,
                "git_commit_sha": git_sha,
            }
        )
        mlflow.log_metrics(
            {
                "test_macro_f1": cls_metrics["macro_f1"],
                "test_weighted_f1": cls_metrics["weighted_f1"],
                "test_accuracy": cls_metrics["accuracy"],
                "invalid_label_rate": invalid_rate,
                "tokens_in_total": tokens_in_total,
                "tokens_out_total": tokens_out_total,
                "tokens_in_avg": tokens_in_avg,
                "tokens_out_avg": tokens_out_avg,
                "cost_usd": cost_usd,
                "warmup_load_ms": round(warmup_ms, 2),
                **lat_stats,
            }
        )
        mlflow.set_tags(
            {
                "lab": "lab-3",
                "run_type": "llm_baseline",
                "inference_mode": "local_ollama" if is_local else "remote_api",
                "prompt_sha256": prompt_sha256,
                "dvc_data_hash": dvc_hash,
                "git_commit_sha": git_sha,
                "git_dirty": str(is_dirty).lower(),
            }
        )
        mlflow.log_artifact(str(prompt_path), artifact_path="prompts")
        mlflow.log_artifact(str(OUT_SUMMARY_PATH), artifact_path="reports")

        print("\n=== Результати LLM Baseline (залоговано в MLflow) ===")
        print(f"Run ID:            {run.info.run_id}")
        print(f"Run Name:          {run_name}")
        print(f"Prompt SHA-256:    {prompt_sha256}")
        print(
            f"Test Macro-F1:     {cls_metrics['macro_f1']:.4f} "
            f"(Weighted-F1: {cls_metrics['weighted_f1']:.4f}, "
            f"Accuracy: {cls_metrics['accuracy']:.4f})"
        )
        print(f"Invalid labels:    {invalid_rate:.2%}")
        print(
            f"Tokens (in / out): {tokens_in_total} / {tokens_out_total} "
            f"(avg {tokens_in_avg:.1f} / {tokens_out_avg:.1f})"
        )
        print(
            f"Latency:           cold={lat_stats['latency_cold_ms']} мс | "
            f"p50={lat_stats['latency_p50_ms']} мс | "
            f"p95={lat_stats['latency_p95_ms']} мс | "
            f"total={lat_stats['compute_time_total_s']} с"
        )


if __name__ == "__main__":
    main()
