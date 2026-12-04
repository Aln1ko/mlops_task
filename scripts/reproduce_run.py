"""Скрипт відтворення ML-запуску за ідентифікаторами походження (Run ID або DVC hash + Git SHA).

Виконує:
1. Отримання цільових параметрів, хешу даних (DVC) та референсної метрики з MLflow Run
   або з аргументів командного рядка.
2. Відновлення потрібної версії датасету через DVC (minio або публічний dagshub) + перевірку MD5.
3. Повторне навчання моделі з тими самими гіперпараметрами та логування запуску в MLflow.
4. Перевірку відтворюваності: |actual_test_macro_f1 - expected_test_macro_f1| <= tolerance.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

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
    compute_file_md5,
    configure_mlflow_env,
    get_dvc_data_hash,
    get_git_lineage,
)

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "News_Category_Dataset_v3.json"
DVC_FILE_PATH = PROJECT_ROOT / "data" / "raw" / "News_Category_Dataset_v3.json.dvc"
FEATURE_REPO_DIR = PROJECT_ROOT / "feature_repo"
PARQUET_PATH = PROJECT_ROOT / "data" / "features" / "author_features.parquet"


def parse_args() -> argparse.Namespace:
    """Розбирає аргументи командного рядка для відтворення експерименту."""
    parser = argparse.ArgumentParser(
        description="Відтворення запуску навчання за Run ID або за DVC-хешем даних та Git SHA."
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default="",
        help="Ідентифікатор запуску MLflow, який потрібно відтворити.",
    )
    parser.add_argument(
        "--data-hash",
        type=str,
        default="",
        help="Очікуваний DVC MD5-хеш датасету.",
    )
    parser.add_argument(
        "--git-commit",
        type=str,
        default="",
        help="Очікуваний Git commit SHA коду.",
    )
    parser.add_argument(
        "--c-reg",
        type=float,
        default=None,
        help="Коефіцієнт регуляризації LogisticRegression (якщо не задано --run-id).",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=None,
        help="Розмір словника TF-IDF (якщо не задано --run-id).",
    )
    parser.add_argument(
        "--expected-macro-f1",
        type=float,
        default=None,
        help="Очікуване значення test_macro_f1 для перевірки похибки.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.005,
        help="Максимально допустиме відхилення метрики (за замовчуванням 0.005).",
    )
    return parser.parse_args()


def _restore_dvc_dataset() -> None:
    """Підтягує датасет із дефолтного remote (minio) або публічного dagshub та робить checkout."""
    if not DVC_FILE_PATH.exists():
        return

    pull_res = subprocess.run(
        [sys.executable, "-m", "dvc", "pull", str(DVC_FILE_PATH)],
        cwd=str(PROJECT_ROOT),
        check=False,
    )
    if pull_res.returncode != 0 and not RAW_DATA_PATH.exists():
        subprocess.run(
            [sys.executable, "-m", "dvc", "pull", "-r", "dagshub", str(DVC_FILE_PATH)],
            cwd=str(PROJECT_ROOT),
            check=False,
        )

    subprocess.run(
        [sys.executable, "-m", "dvc", "checkout", str(DVC_FILE_PATH)],
        cwd=str(PROJECT_ROOT),
        check=True,
    )


def main() -> None:
    """Запускає процедуру відтворення навчання та валідації метрики."""
    args = parse_args()
    configure_mlflow_env(PROJECT_ROOT)
    client = MlflowClient()

    expected_data_hash = args.data_hash
    expected_git_sha = args.git_commit
    c_reg = args.c_reg if args.c_reg is not None else 0.5
    max_features = args.max_features if args.max_features is not None else 30000
    expected_f1 = args.expected_macro_f1

    if args.run_id:
        run_info = client.get_run(args.run_id)
        params = run_info.data.params
        metrics = run_info.data.metrics
        tags = run_info.data.tags

        expected_data_hash = expected_data_hash or params.get(
            "dvc_data_hash", tags.get("dvc_data_hash", "")
        )
        expected_git_sha = expected_git_sha or params.get(
            "git_commit_sha", tags.get("git_commit_sha", "")
        )
        if args.c_reg is None and "c_reg" in params:
            c_reg = float(params["c_reg"])
        if args.max_features is None and "max_features" in params:
            max_features = int(params["max_features"])
        if expected_f1 is None and "test_macro_f1" in metrics:
            expected_f1 = float(metrics["test_macro_f1"])

    current_git_sha, _ = get_git_lineage(PROJECT_ROOT)
    if expected_git_sha and not current_git_sha.startswith(expected_git_sha[:7]):
        print(
            f"[WARN] Поточний HEAD ({current_git_sha[:7]}) відрізняється від цільового "
            f"коміту ({expected_git_sha[:7]}). Підтягуємо .dvc-файл із потрібного коміту..."
        )
        subprocess.run(
            [
                "git",
                "checkout",
                expected_git_sha,
                "--",
                "data/raw/News_Category_Dataset_v3.json.dvc",
            ],
            cwd=str(PROJECT_ROOT),
            check=False,
        )

    print("1. Відновлення потрібної версії даних через DVC (dvc pull + dvc checkout)...")
    _restore_dvc_dataset()

    actual_data_hash = get_dvc_data_hash(RAW_DATA_PATH)
    disk_md5 = compute_file_md5(RAW_DATA_PATH)
    if expected_data_hash and (
        actual_data_hash != expected_data_hash or disk_md5 != expected_data_hash
    ):
        raise RuntimeError(
            f"Невідповідність версії даних! Очікувався MD5={expected_data_hash}, "
            f"на диску MD5={disk_md5}."
        )
    print(f"   Версію даних підтверджено: MD5={disk_md5}")

    print("2. Підготовка ознак і запуск повторного навчання...")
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

    mlflow.set_experiment(DEFAULT_EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"reproduce-{disk_md5[:8]}") as repro_run:
        pipeline = build_ml_pipeline(max_features=max_features, c_reg=c_reg)
        pipeline.fit(X_train, y_train)

        val_m = evaluate_predictions(y_val, pipeline.predict(X_val))
        test_m = evaluate_predictions(y_test, pipeline.predict(X_test))

        mlflow.log_params(
            {
                "model_type": "LogisticRegression",
                "c_reg": c_reg,
                "max_features": max_features,
                "dvc_data_hash": disk_md5,
                "git_commit_sha": expected_git_sha or current_git_sha,
                "reproduced_from_run_id": args.run_id or "manual",
            }
        )
        mlflow.log_metrics(
            {
                "val_macro_f1": val_m["macro_f1"],
                "val_weighted_f1": val_m["weighted_f1"],
                "val_accuracy": val_m["accuracy"],
                "test_macro_f1": test_m["macro_f1"],
                "test_weighted_f1": test_m["weighted_f1"],
                "test_accuracy": test_m["accuracy"],
            }
        )
        mlflow.set_tags(
            {
                "dvc_data_hash": disk_md5,
                "git_commit_sha": expected_git_sha or current_git_sha,
                "run_type": "reproduction",
            }
        )

        actual_f1 = test_m["macro_f1"]
        print(f"3. Залоговано відтворений запуск: run_id={repro_run.info.run_id}")
        print(f"   Отриманий Test Macro-F1: {actual_f1:.4f}")

        if expected_f1 is not None:
            diff = abs(actual_f1 - expected_f1)
            print(
                f"   Очікуваний Test Macro-F1: {expected_f1:.4f} | "
                f"Відхилення: {diff:.4f} (допуск <= {args.tolerance:.4f})"
            )
            if diff > args.tolerance:
                raise SystemExit(
                    f"[FAIL] Метрика вийшла за межі допустимої похибки "
                    f"({diff:.4f} > {args.tolerance:.4f})!"
                )
            print("[PASS] Відтворюваність підтверджено в межах допустимої похибки!")


if __name__ == "__main__":
    main()
