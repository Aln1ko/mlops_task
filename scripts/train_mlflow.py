"""Трекінг серії ML-експериментів у MLflow та реєстрація champion-моделі з lineage.

Запускає 3 конфігурації TF-IDF + Feast + LogisticRegression на часовому розбитті
без витоку даних, логує параметри, метрики, артефакти моделі, DVC-хеш даних та
Git commit SHA у MLflow Server, після чого реєструє найкращу модель за val_macro_f1
у Model Registry з тегами походження та аліасом 'champion'.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from news_classifier.modeling import (  # noqa: E402
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    TEXT_COL,
    attach_feast_features,
    build_ml_pipeline,
    evaluate_predictions,
    impute_author_fallbacks,
    load_cleaned_news,
    split_by_time,
)
from news_classifier.tracking import (  # noqa: E402
    DEFAULT_EXPERIMENT_NAME,
    REGISTERED_MODEL_NAME,
    configure_mlflow_env,
    get_dvc_data_hash,
    get_git_lineage,
    register_champion_model,
)

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "News_Category_Dataset_v3.json"
FEATURE_REPO_DIR = PROJECT_ROOT / "feature_repo"
PARQUET_PATH = PROJECT_ROOT / "data" / "features" / "author_features.parquet"
SUMMARY_OUT_PATH = PROJECT_ROOT / "data" / "processed" / "mlflow_runs_summary.json"

EXPERIMENT_CONFIGS: list[dict[str, float | int | str]] = [
    {"run_name": "logreg-c2.0-vocab25k", "c_reg": 2.0, "max_features": 25000},
    {"run_name": "logreg-c0.5-vocab30k", "c_reg": 0.5, "max_features": 30000},
    {"run_name": "logreg-c1.0-vocab30k", "c_reg": 1.0, "max_features": 30000},
]


def main() -> None:
    """Виконує серію запусків у MLflow і реєструє найкращу модель як champion."""
    tracking_uri = configure_mlflow_env(PROJECT_ROOT)
    mlflow.set_experiment(DEFAULT_EXPERIMENT_NAME)

    dvc_hash = get_dvc_data_hash(RAW_DATA_PATH)
    git_sha, is_dirty = get_git_lineage(PROJECT_ROOT)

    print(f"MLflow Tracking URI: {tracking_uri}")
    print(f"Lineage -> dvc_data_hash={dvc_hash} | git_commit_sha={git_sha} (dirty={is_dirty})")

    raw_df = load_cleaned_news(RAW_DATA_PATH)
    df = attach_feast_features(
        raw_df,
        feature_repo_dir=FEATURE_REPO_DIR,
        parquet_path=PARQUET_PATH,
    )
    train_df, val_df, test_df = split_by_time(df)
    train_df, val_df, test_df = impute_author_fallbacks(train_df, val_df, test_df)

    feature_cols = [TEXT_COL, *NUMERIC_COLS, *CATEGORICAL_COLS]
    X_train, y_train = train_df[feature_cols], train_df["category"]
    X_val, y_val = val_df[feature_cols], val_df["category"]
    X_test, y_test = test_df[feature_cols], test_df["category"]

    best_run_id = ""
    best_val_f1 = -1.0
    best_metrics: dict[str, float] = {}
    all_runs: list[dict[str, object]] = []

    for cfg in EXPERIMENT_CONFIGS:
        run_name = str(cfg["run_name"])
        c_reg = float(cfg["c_reg"])
        max_features = int(cfg["max_features"])

        print(f"\n--- Запуск експерименту: {run_name} (C={c_reg}, max_features={max_features}) ---")
        with mlflow.start_run(run_name=run_name) as run:
            pipeline = build_ml_pipeline(max_features=max_features, c_reg=c_reg)
            pipeline.fit(X_train, y_train)

            train_m = evaluate_predictions(y_train, pipeline.predict(X_train))
            val_m = evaluate_predictions(y_val, pipeline.predict(X_val))
            test_m = evaluate_predictions(y_test, pipeline.predict(X_test))

            params = {
                "model_type": "LogisticRegression",
                "c_reg": c_reg,
                "max_features": max_features,
                "ngram_range": "(1, 2)",
                "class_weight": "balanced",
                "feature_version": "v1",
                "train_period": "2012-01-01..2014-12-31",
                "val_period": "2015-01-01..2015-12-31",
                "test_period": "2016-01-01..2016-12-31",
                "dvc_data_hash": dvc_hash,
                "git_commit_sha": git_sha,
            }
            metrics = {
                "train_macro_f1": train_m["macro_f1"],
                "train_weighted_f1": train_m["weighted_f1"],
                "train_accuracy": train_m["accuracy"],
                "val_macro_f1": val_m["macro_f1"],
                "val_weighted_f1": val_m["weighted_f1"],
                "val_accuracy": val_m["accuracy"],
                "test_macro_f1": test_m["macro_f1"],
                "test_weighted_f1": test_m["weighted_f1"],
                "test_accuracy": test_m["accuracy"],
            }
            tags = {
                "dvc_data_hash": dvc_hash,
                "git_commit_sha": git_sha,
                "git_short_sha": git_sha[:7],
                "git_dirty": str(is_dirty).lower(),
                "feature_version": "v1",
            }

            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.set_tags(tags)
            mlflow.sklearn.log_model(sk_model=pipeline, artifact_path="model")

            run_id = run.info.run_id
            print(
                f"   run_id={run_id} | val_macro_f1={metrics['val_macro_f1']:.4f} "
                f"| test_macro_f1={metrics['test_macro_f1']:.4f}"
            )

            all_runs.append(
                {
                    "run_id": run_id,
                    "run_name": run_name,
                    "params": params,
                    "metrics": metrics,
                }
            )
            if metrics["val_macro_f1"] > best_val_f1:
                best_val_f1 = metrics["val_macro_f1"]
                best_run_id = run_id
                best_metrics = metrics

    version = register_champion_model(
        run_id=best_run_id,
        dvc_data_hash=dvc_hash,
        git_commit_sha=git_sha,
        metrics=best_metrics,
    )

    summary = {
        "registered_model": REGISTERED_MODEL_NAME,
        "alias": "champion",
        "champion_version": version,
        "champion_run_id": best_run_id,
        "dvc_data_hash": dvc_hash,
        "git_commit_sha": git_sha,
        "champion_metrics": best_metrics,
        "runs": all_runs,
    }
    SUMMARY_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Реєстрація моделі завершена ===")
    print(f"Model: {REGISTERED_MODEL_NAME} | Version: {version} | Alias: @champion")
    print(f"Champion Run ID: {best_run_id}")
    print(f"DVC Data Hash:   {dvc_hash}")
    print(f"Git Commit SHA:  {git_sha}")
    print(
        f"Test Macro-F1:   {best_metrics['test_macro_f1']:.4f} "
        f"(Val Macro-F1: {best_metrics['val_macro_f1']:.4f})"
    )


if __name__ == "__main__":
    main()
