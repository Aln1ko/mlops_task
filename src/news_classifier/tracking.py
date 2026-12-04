"""Утиліти для трекінгу експериментів у MLflow, відстеження lineage та Model Registry.

Забезпечує автоматичне отримання ідентифікаторів походження (DVC MD5-хешу даних
та Git commit SHA коду), налаштування підключення до MLflow Tracking Server
і реєстрацію найкращої версії моделі під аліасом 'champion'.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import mlflow
import yaml
from mlflow.tracking import MlflowClient

REGISTERED_MODEL_NAME = "news-category-classifier"
DEFAULT_TRACKING_URI = "http://localhost:5000"
DEFAULT_EXPERIMENT_NAME = "news-category-classification"


def configure_mlflow_env(project_root: Path) -> str:
    """Налаштовує змінні середовища для підключення до MLflow та MinIO S3 із .env."""
    dotenv_path = project_root / ".env"
    if dotenv_path.exists():
        for line in dotenv_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, val = stripped.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))

    tracking_uri = os.environ.setdefault("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", "http://localhost:9000")

    minio_user = os.environ.get("MINIO_ROOT_USER", "admin")
    minio_pass = os.environ.get("MINIO_ROOT_PASSWORD", "admin_local_pass")
    os.environ.setdefault("AWS_ACCESS_KEY_ID", minio_user)
    os.environ.setdefault("AWS_SECRET_ACCESS_KEY", minio_pass)
    os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")

    mlflow.set_tracking_uri(tracking_uri)
    return tracking_uri


def compute_file_md5(file_path: Path) -> str:
    """Обчислює MD5-хеш файлу потоково без завантаження всього файлу в пам'ять."""
    hasher = hashlib.md5()
    with file_path.open("rb") as f_obj:
        for chunk in iter(lambda: f_obj.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_dvc_data_hash(raw_data_path: Path) -> str:
    """Зчитує DVC MD5-хеш із .dvc-файлу або обчислює MD5 напряму як резервний варіант."""
    dvc_file = raw_data_path.with_suffix(raw_data_path.suffix + ".dvc")
    if dvc_file.exists():
        meta = yaml.safe_load(dvc_file.read_text(encoding="utf-8")) or {}
        outs = meta.get("outs", [])
        if outs and isinstance(outs[0], dict) and "md5" in outs[0]:
            return str(outs[0]["md5"])
    return compute_file_md5(raw_data_path)


def get_git_lineage(project_root: Path) -> tuple[str, bool]:
    """Повертає повний Git commit SHA поточного коміту та ознаку наявності незакомічених змін."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(project_root),
            text=True,
        ).strip()
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(project_root),
            text=True,
        ).strip()
        return sha, bool(dirty_out)
    except Exception:
        return "unknown", True


def register_champion_model(
    run_id: str,
    dvc_data_hash: str,
    git_commit_sha: str,
    metrics: dict[str, float],
    model_name: str = REGISTERED_MODEL_NAME,
    alias: str = "champion",
) -> str:
    """Реєструє модель із вказаного запуску в Model Registry, додає теги lineage та аліас."""
    model_uri = f"runs:/{run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=model_name)

    client = MlflowClient()
    tags = {
        "dvc_data_hash": dvc_data_hash,
        "git_commit_sha": git_commit_sha,
        "feature_version": "v1",
        "val_macro_f1": f"{metrics['val_macro_f1']:.4f}",
        "test_macro_f1": f"{metrics['test_macro_f1']:.4f}",
    }
    for tag_key, tag_val in tags.items():
        client.set_model_version_tag(
            name=model_name,
            version=str(mv.version),
            key=tag_key,
            value=tag_val,
        )

    client.set_registered_model_alias(
        name=model_name,
        alias=alias,
        version=str(mv.version),
    )
    return str(mv.version)
