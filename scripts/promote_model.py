"""Просування нової версії моделі або перемикання аліасу в MLflow Model Registry."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from news_classifier.tracking import (  # noqa: E402
    DEFAULT_EXPERIMENT_NAME,
    REGISTERED_MODEL_NAME,
    configure_mlflow_env,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Promote a new model version in MLflow Registry.")
    parser.add_argument(
        "--version",
        type=str,
        default="",
        help="Існуюча версія моделі для призначення аліасу (якщо порожньо — реєструє нову).",
    )
    parser.add_argument("--alias", type=str, default="champion", help="Назва аліасу.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tracking_uri = configure_mlflow_env(PROJECT_ROOT)
    client = MlflowClient(tracking_uri=tracking_uri)

    if args.version:
        target_version = args.version
    else:
        current_mv = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, args.alias)
        exp = client.get_experiment_by_name(DEFAULT_EXPERIMENT_NAME)
        if exp is None:
            raise RuntimeError(f"Експеримент '{DEFAULT_EXPERIMENT_NAME}' не знайдено.")

        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            filter_string="params.model_type = 'LogisticRegression'",
            order_by=["metrics.val_macro_f1 DESC"],
        )
        candidate = next((r for r in runs if r.info.run_id != current_mv.run_id), None)
        if candidate is None:
            raise RuntimeError("Не знайдено іншого запуску для реєстрації нової версії.")

        mv = mlflow.register_model(
            model_uri=f"runs:/{candidate.info.run_id}/model",
            name=REGISTERED_MODEL_NAME,
        )
        target_version = str(mv.version)
        client.set_model_version_tag(
            REGISTERED_MODEL_NAME, target_version, "promoted_from_run", candidate.info.run_id
        )

    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias=args.alias,
        version=target_version,
    )
    updated = client.get_model_version_by_alias(REGISTERED_MODEL_NAME, args.alias)
    print(
        f"Alias '@{args.alias}' для '{REGISTERED_MODEL_NAME}' встановлено на "
        f"version={updated.version} (run_id={updated.run_id})"
    )


if __name__ == "__main__":
    main()
