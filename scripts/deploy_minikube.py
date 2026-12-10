"""Однокомандне розгортання повного стеку в Minikube та димовий тест (Lab 4)."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DOCKER_IMAGES: list[tuple[str, str]] = [
    ("news-mlflow:latest", "docker/mlflow/Dockerfile"),
    ("news-ml-service:latest", "docker/ml-service/Dockerfile"),
    ("news-llm-service:latest", "docker/llm-service/Dockerfile"),
    ("news-drift-monitor:latest", "docker/drift-monitor/Dockerfile"),
]

CORE_DEPLOYMENTS = ["postgres", "mlflow"]
ALL_DEPLOYMENTS = [
    "postgres",
    "mlflow",
    "ml-service",
    "llm-service",
    "pushgateway",
    "prometheus",
    "grafana",
    "alertmanager",
    "drift-remediation",
]


def parse_args() -> argparse.Namespace:
    """Розбирає параметри запуску розгортання."""
    parser = argparse.ArgumentParser(
        description="Deploy the full MLOps stack to Minikube and run a smoke test."
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Пропустити docker build та minikube image load (якщо образи вже завантажені).",
    )
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Пропустити індексацію RAG, навіть якщо таблиця news_rag_chunks порожня.",
    )
    return parser.parse_args()


def _run(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    check: bool = True,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Виконує зовнішню команду в корені проєкту."""
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    return subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        env=env,
        check=check,
        text=True,
        capture_output=capture_output,
    )


def _pick_port(preferred: int) -> int:
    """Повертає preferred порт, якщо він вільний, інакше довільний вільний порт."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])


def _wait_tcp(port: int, timeout_s: float = 20.0) -> None:
    """Чекає, доки локальний порт почне приймати TCP-з'єднання."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.3)
    raise TimeoutError(f"Port-forward на 127.0.0.1:{port} не відкрився за {timeout_s:.0f} с.")


@contextmanager
def _port_forward(service: str, remote_port: int, preferred_local: int) -> Iterator[int]:
    """Тимчасово відкриває kubectl port-forward і гарантовано закриває його при виході."""
    local_port = _pick_port(preferred_local)
    proc = subprocess.Popen(
        ["kubectl", "port-forward", f"svc/{service}", f"{local_port}:{remote_port}"],
        cwd=PROJECT_ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_tcp(local_port)
        yield local_port
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def ensure_minikube() -> None:
    """Запускає кластер Minikube, якщо він зупинений або ще не створений."""
    status = _run(["minikube", "status"], check=False, capture_output=True)
    if status.returncode == 0:
        print("Minikube вже запущений.", flush=True)
        return
    print("Запуск кластера Minikube...", flush=True)
    _run(["minikube", "start"])


def ensure_data_available() -> bool:
    """Перевіряє наявність сирого датасету; на чистому клоні намагається виконати dvc pull."""
    raw_path = PROJECT_ROOT / "data" / "raw" / "News_Category_Dataset_v3.json"
    if raw_path.exists():
        return True
    print("Датасет не знайдено локально — спроба завантажити через dvc pull...", flush=True)
    res = _run([sys.executable, "-m", "dvc", "pull", "-r", "dagshub"], check=False)
    if res.returncode != 0 or not raw_path.exists():
        print(
            "УВАГА: не вдалося завантажити data/raw/News_Category_Dataset_v3.json через dvc pull.",
            flush=True,
        )
        return False
    return True


def build_and_load_images() -> None:
    """Збирає всі Docker-образи сервісів та завантажує їх у Minikube."""
    for image_tag, dockerfile in DOCKER_IMAGES:
        _run(["docker", "build", "-f", dockerfile, "-t", image_tag, "."])
        _run(["minikube", "image", "load", image_tag])


def wait_deployments(names: list[str], timeout_s: int = 240) -> None:
    """Очікує готовності (rollout status) перелічених Deployment."""
    for name in names:
        _run(
            [
                "kubectl",
                "rollout",
                "status",
                f"deployment/{name}",
                f"--timeout={timeout_s}s",
            ]
        )


def _mlflow_has_champion() -> bool:
    """Перевіряє через K8s API proxy, чи існує аліас @champion у кластерному MLflow."""
    path = (
        "/api/v1/namespaces/default/services/mlflow:5000/proxy/"
        "api/2.0/mlflow/registered-models/alias"
        "?name=news-category-classifier&alias=champion"
    )
    res = _run(["kubectl", "get", "--raw", path], check=False, capture_output=True)
    return res.returncode == 0 and "model_version" in res.stdout


def ensure_mlflow_model() -> None:
    """Якщо @champion відсутній у кластерному MLflow, навчає та реєструє модель."""
    if _mlflow_has_champion():
        print("Модель news-category-classifier@champion вже зареєстрована в MLflow.", flush=True)
        return

    if not ensure_data_available():
        raise RuntimeError(
            "Неможливо навчити модель на чистому клоні без data/raw/News_Category_Dataset_v3.json."
        )

    print("Модель @champion ще не зареєстрована — запуск навчання scripts/train_mlflow.py...")
    with _port_forward("mlflow", 5000, preferred_local=5000) as local_port:
        env = os.environ.copy()
        env["MLFLOW_TRACKING_URI"] = f"http://127.0.0.1:{local_port}"
        _run([sys.executable, "scripts/train_mlflow.py"], env=env)

    # Перезапускаємо ml-service, щоб він одразу завантажив щойно зареєстровану модель
    _run(["kubectl", "rollout", "restart", "deployment/ml-service"])


def _rag_chunks_count() -> int:
    """Повертає кількість рядків у таблиці news_rag_chunks (0, якщо таблиці немає)."""
    sql = (
        "SELECT CASE WHEN to_regclass('public.news_rag_chunks') IS NULL "
        "THEN 0 ELSE (SELECT COUNT(*) FROM news_rag_chunks) END;"
    )
    res = _run(
        [
            "kubectl",
            "exec",
            "deploy/postgres",
            "--",
            "psql",
            "-U",
            "mlops",
            "-d",
            "news_warehouse",
            "-tAc",
            sql,
        ],
        check=False,
        capture_output=True,
    )
    if res.returncode != 0:
        return 0
    try:
        return int(res.stdout.strip())
    except ValueError:
        return 0


def ensure_rag_ingested() -> None:
    """Індексує документи RAG у pgvector, якщо таблиця news_rag_chunks порожня."""
    count = _rag_chunks_count()
    if count > 0:
        print(f"Індекс RAG (news_rag_chunks) вже містить {count} чанків.", flush=True)
        return

    ingest_script = PROJECT_ROOT / "scripts" / "ingest_rag.py"
    if not ingest_script.exists() or not ensure_data_available():
        print("Пропуск індексації RAG (відсутній скрипт або сирий датасет).", flush=True)
        return

    print("Таблиця news_rag_chunks порожня — запуск scripts/ingest_rag.py...", flush=True)
    with _port_forward("postgres", 5432, preferred_local=5432) as local_port:
        env = os.environ.copy()
        env["POSTGRES_HOST"] = "127.0.0.1"
        env["POSTGRES_PORT"] = str(local_port)
        env["POSTGRES_USER"] = "mlops"
        env["POSTGRES_PASSWORD"] = "mlops_local_pass"
        env["POSTGRES_DB"] = "news_warehouse"
        env["NEWS_DB_URL"] = (
            f"postgresql+psycopg2://mlops:mlops_local_pass@127.0.0.1:{local_port}/news_warehouse"
        )
        _run([sys.executable, "scripts/ingest_rag.py"], env=env)


def run_smoke_test() -> dict[str, object]:
    """Виконує димовий тест /health для обох сервісів та POST /predict для ml-service."""
    llm_health = _run(
        [
            "kubectl",
            "get",
            "--raw",
            "/api/v1/namespaces/default/services/llm-service:8001/proxy/health",
        ],
        capture_output=True,
    )
    print(f"LLM-service /health: {llm_health.stdout.strip()}", flush=True)

    payload = {
        "headline": "Senate Passes Major Infrastructure Bill",
        "short_description": "Bipartisan vote concludes weeks of negotiations in Congress.",
    }
    with _port_forward("ml-service", 8000, preferred_local=18000) as local_port:
        base_url = f"http://127.0.0.1:{local_port}"
        health_resp = requests.get(f"{base_url}/health", timeout=15)
        health_resp.raise_for_status()
        print(f"ML-service /health: {health_resp.text}", flush=True)

        pred_resp = requests.post(f"{base_url}/predict", json=payload, timeout=15)
        pred_resp.raise_for_status()
        body = pred_resp.json()

    if "category" not in body or "model_version" not in body:
        raise RuntimeError(f"Неочікуваний формат відповіді /predict: {body}")

    print("\nSmoke test POST /predict успішний:")
    print(json.dumps(body, indent=2, ensure_ascii=False), flush=True)
    return body


def main() -> None:
    """Точка входу для повного підняття стеку та димового тесту."""
    args = parse_args()
    t0 = time.perf_counter()

    ensure_minikube()
    if not args.skip_build:
        build_and_load_images()

    _run(["kubectl", "apply", "-f", "k8s/"])
    wait_deployments(CORE_DEPLOYMENTS)
    ensure_mlflow_model()
    if not args.skip_ingest:
        ensure_rag_ingested()

    wait_deployments(ALL_DEPLOYMENTS)
    run_smoke_test()

    print("\nПоточний стан кластера (kubectl get pods,svc,cronjob):")
    _run(["kubectl", "get", "pods,svc,cronjob"])

    elapsed = time.perf_counter() - t0
    mins, secs = divmod(int(elapsed), 60)
    print(f"\nПовний стек піднято і перевірено за {mins} хв {secs} с ({elapsed:.1f} с).")


if __name__ == "__main__":
    main()
