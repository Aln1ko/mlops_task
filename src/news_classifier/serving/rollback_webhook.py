"""Webhook-сервіс автоматичного відкату моделі @champion у MLflow за тригером Alertmanager."""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime
from typing import Any

from fastapi import FastAPI
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

logger = logging.getLogger("news_classifier.drift_remediation")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

TARGET_ALERT_NAME = os.environ.get("ROLLBACK_ALERT_NAME", "NewsInputDriftCritical")
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MLFLOW_MODEL_NAME = os.environ.get("MLFLOW_MODEL_NAME", "news-category-classifier")
MLFLOW_MODEL_ALIAS = os.environ.get("MLFLOW_MODEL_ALIAS", "champion")

app = FastAPI(title="News Drift Remediation Webhook", version="1.0.0")
_EVENT_LOG: list[dict[str, Any]] = []


class AlertItem(BaseModel):
    """Окремий алерт у payload від Prometheus Alertmanager."""

    status: str = ""
    labels: dict[str, str] = Field(default_factory=dict)
    annotations: dict[str, str] = Field(default_factory=dict)
    startsAt: str = ""
    fingerprint: str = ""


class AlertmanagerPayload(BaseModel):
    """Стандартний webhook-пакет від Prometheus Alertmanager."""

    receiver: str = ""
    status: str = ""
    alerts: list[AlertItem] = Field(default_factory=list)


def _rollback_champion_in_mlflow(trigger_alert: AlertItem) -> dict[str, Any]:
    """Переносить аліас @champion на найновішу попередню версію моделі в MLflow."""
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    current = client.get_model_version_by_alias(MLFLOW_MODEL_NAME, MLFLOW_MODEL_ALIAS)
    current_ver = int(current.version)

    all_versions = client.search_model_versions(f"name='{MLFLOW_MODEL_NAME}'")
    prev_versions = sorted(
        (int(mv.version) for mv in all_versions if int(mv.version) < current_ver),
        reverse=True,
    )

    now_iso = datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not prev_versions:
        result = {
            "action": "noop",
            "reason": "no_previous_version",
            "model_name": MLFLOW_MODEL_NAME,
            "current_version": str(current_ver),
            "alertname": trigger_alert.labels.get("alertname", TARGET_ALERT_NAME),
            "timestamp_utc": now_iso,
        }
        logger.info("Rollback skipped (already on earliest version %s).", current_ver)
        return result

    target_ver = prev_versions[0]
    alert_name = trigger_alert.labels.get("alertname", TARGET_ALERT_NAME)

    client.set_registered_model_alias(MLFLOW_MODEL_NAME, MLFLOW_MODEL_ALIAS, str(target_ver))
    client.set_registered_model_alias(MLFLOW_MODEL_NAME, "rolled_back", str(current_ver))
    client.set_model_version_tag(
        MLFLOW_MODEL_NAME,
        str(target_ver),
        "rollback_trigger",
        f"alertmanager:{alert_name}",
    )
    client.set_model_version_tag(
        MLFLOW_MODEL_NAME,
        str(target_ver),
        "rollback_from_version",
        str(current_ver),
    )
    client.set_model_version_tag(
        MLFLOW_MODEL_NAME,
        str(target_ver),
        "rollback_at_utc",
        now_iso,
    )

    result = {
        "action": "rollback_completed",
        "model_name": MLFLOW_MODEL_NAME,
        "alias": MLFLOW_MODEL_ALIAS,
        "from_version": str(current_ver),
        "to_version": str(target_ver),
        "trigger": f"alertmanager:{alert_name}",
        "alert_starts_at": trigger_alert.startsAt,
        "alert_fingerprint": trigger_alert.fingerprint,
        "timestamp_utc": now_iso,
    }
    logger.info(
        "Automated rollback executed by Alertmanager (%s): %s @%s moved from v%s -> v%s",
        alert_name,
        MLFLOW_MODEL_NAME,
        MLFLOW_MODEL_ALIAS,
        current_ver,
        target_ver,
    )
    return result


@app.get("/health")
def health() -> dict[str, str]:
    """Перевірка готовності та життєздатності сервісу."""
    return {"status": "ok", "target_alert": TARGET_ALERT_NAME}


@app.get("/events")
def events() -> dict[str, Any]:
    """Повертає журнал автоматичних спрацювань, отриманих від Alertmanager."""
    return {"count": len(_EVENT_LOG), "events": _EVENT_LOG}


@app.post("/webhook/alertmanager")
def handle_alertmanager_webhook(payload: AlertmanagerPayload) -> dict[str, Any]:
    """Обробляє сповіщення Alertmanager та виконує відкат при firing NewsInputDriftCritical."""
    matching = [
        alert
        for alert in payload.alerts
        if alert.status == "firing" and alert.labels.get("alertname") == TARGET_ALERT_NAME
    ]
    if not matching:
        logger.info(
            "Ignored Alertmanager webhook: status=%s, alerts=%d",
            payload.status,
            len(payload.alerts),
        )
        return {"status": "ignored", "reason": "no_matching_firing_alert"}

    result = _rollback_champion_in_mlflow(matching[0])
    _EVENT_LOG.append(result)
    return result
