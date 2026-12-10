"""Завдання моніторингу дрейфу (Evidently DataDriftPreset -> Prometheus Pushgateway)."""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway
from sklearn.metrics import accuracy_score, f1_score
from sqlalchemy import create_engine, text

logger = logging.getLogger("news_classifier.drift_monitor")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

FEATURE_COLUMNS = [
    "headline_len_chars",
    "headline_word_count",
    "desc_word_count",
    "uppercase_ratio",
    "has_author",
    "day_of_week",
    "is_weekend",
    "author_articles_30d",
    "author_avg_headline_len_30d",
    "author_top_category_90d",
]
MONITORED_COLUMNS = [*FEATURE_COLUMNS, "predicted_category"]


def _load_current_window(db_url: str, window_limit: int) -> pd.DataFrame:
    """Зчитує останні записи обслужених запитів із таблиці inference_logs."""
    engine = create_engine(db_url, future=True)
    query = text(
        """
        SELECT
            request_id,
            timestamp,
            headline_len_chars,
            headline_word_count,
            desc_word_count,
            uppercase_ratio,
            has_author,
            day_of_week,
            is_weekend,
            author_articles_30d,
            author_avg_headline_len_30d,
            author_top_category_90d,
            predicted_category,
            confidence,
            needs_manual_review,
            model_version
        FROM inference_logs
        ORDER BY timestamp DESC
        LIMIT :limit
        """
    )
    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params={"limit": window_limit})

        # Перевіряємо, чи надійшли відкладені редакторські мітки
        # (якщо створена таблиця ground_truth)
        has_gt_table = conn.execute(
            text("SELECT to_regclass('public.ground_truth_labels') IS NOT NULL")
        ).scalar()
        if has_gt_table and not df.empty:
            gt_df = pd.read_sql(
                text("SELECT request_id, true_category FROM ground_truth_labels"),
                conn,
            )
            df = df.merge(gt_df, on="request_id", how="left")
        else:
            df["true_category"] = None

    engine.dispose()
    return df


def run_drift_check() -> dict[str, Any]:
    """Запускає Evidently DataDriftPreset і надсилає метрики в Prometheus Pushgateway."""
    db_url = os.environ["NEWS_DB_URL"]
    reference_path = Path(
        os.environ.get("REFERENCE_DATA_PATH", "/app/configs/reference_window.csv")
    )
    pushgateway_url = os.environ.get("PUSHGATEWAY_URL", "http://pushgateway:9091")
    job_name = os.environ.get("DRIFT_JOB_NAME", "evidently_drift_monitor")
    window_limit = int(os.environ.get("DRIFT_WINDOW_LIMIT", "500"))
    min_rows = int(os.environ.get("MIN_WINDOW_ROWS", "10"))
    reports_dir = Path(os.environ.get("DRIFT_REPORTS_DIR", "/reports"))

    ref_df = pd.read_csv(reference_path)
    cur_full = _load_current_window(db_url=db_url, window_limit=window_limit)

    if len(cur_full) < min_rows:
        logger.warning(
            "Not enough rows in inference_logs (%d < %d). Skipping drift run.",
            len(cur_full),
            min_rows,
        )
        return {"status": "skipped", "rows": len(cur_full)}

    # Порівнюємо на узгодженому наборі колонок (у т.ч. числових та категоріальних)
    ref_eval = ref_df[MONITORED_COLUMNS].copy()
    cur_eval = cur_full[MONITORED_COLUMNS].copy()
    for col in MONITORED_COLUMNS:
        if col in ("author_top_category_90d", "predicted_category"):
            ref_eval[col] = ref_eval[col].astype(str)
            cur_eval[col] = cur_eval[col].astype(str)
        else:
            ref_eval[col] = pd.to_numeric(ref_eval[col], errors="coerce").fillna(0.0)
            cur_eval[col] = pd.to_numeric(cur_eval[col], errors="coerce").fillna(0.0)

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_eval, current_data=cur_eval)
    report_dict = report.as_dict()

    share_drifted = 0.0
    drifted_count = 0
    dataset_drift = 0
    drift_by_cols: dict[str, dict[str, Any]] = {}

    for metric_entry in report_dict.get("metrics", []):
        m_name = metric_entry.get("metric")
        res = metric_entry.get("result", {})
        if m_name == "DatasetDriftMetric":
            share_drifted = float(res.get("share_of_drifted_columns", 0.0))
            drifted_count = int(res.get("number_of_drifted_columns", 0))
            dataset_drift = int(bool(res.get("dataset_drift", False)))
        elif m_name == "DataDriftTable":
            drift_by_cols = res.get("drift_by_columns", {})

    # Збереження HTML та JSON звітів
    reports_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    html_path = reports_dir / f"drift_report_{ts_tag}.html"
    json_path = reports_dir / f"drift_report_{ts_tag}.json"
    report.save_html(str(html_path))

    # Метрики якості, якщо надійшли відкладені мітки true_category
    labeled = cur_full.dropna(subset=["true_category"])
    quality_macro_f1: float | None = None
    quality_accuracy: float | None = None
    if len(labeled) >= 5:
        y_true = labeled["true_category"].astype(str)
        y_pred = labeled["predicted_category"].astype(str)
        quality_macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        quality_accuracy = float(accuracy_score(y_true, y_pred))

    low_conf_share = float((cur_full["confidence"] < 0.45).mean())

    # Відправка (push) метрик у Prometheus Pushgateway
    registry = CollectorRegistry()
    g_share = Gauge(
        "news_drift_share_of_drifted_columns",
        "Share of columns with detected drift (Evidently DataDriftPreset)",
        registry=registry,
    )
    g_count = Gauge(
        "news_drift_drifted_columns_count",
        "Number of drifted columns in current window",
        registry=registry,
    )
    g_dataset = Gauge(
        "news_drift_dataset_detected",
        "1 if dataset-level drift is detected, 0 otherwise",
        registry=registry,
    )
    g_feat_score = Gauge(
        "news_drift_feature_score",
        "Evidently drift score (p-value for KS / chi-square on small samples) per feature",
        ["feature", "stattest"],
        registry=registry,
    )
    g_feat_detected = Gauge(
        "news_drift_feature_detected",
        "1 if drift is detected for feature, 0 otherwise",
        ["feature"],
        registry=registry,
    )
    g_pred_score = Gauge(
        "news_drift_prediction_score",
        "Drift score (p-value) for predicted_category distribution",
        registry=registry,
    )
    g_pred_detected = Gauge(
        "news_drift_prediction_detected",
        "1 if prediction drift is detected, 0 otherwise",
        registry=registry,
    )
    g_low_conf = Gauge(
        "news_drift_low_confidence_share",
        "Share of predictions below confidence threshold in current window",
        registry=registry,
    )
    g_rows = Gauge(
        "news_drift_window_rows",
        "Number of inference log rows evaluated in current window",
        registry=registry,
    )

    g_share.set(round(share_drifted, 4))
    g_count.set(drifted_count)
    g_dataset.set(dataset_drift)
    g_low_conf.set(round(low_conf_share, 4))
    g_rows.set(len(cur_full))

    feature_summary: dict[str, Any] = {}
    for col_name, info in drift_by_cols.items():
        score = float(info.get("drift_score", 1.0))
        detected = int(bool(info.get("drift_detected", False)))
        stattest = str(info.get("stattest_name", "unknown"))
        feature_summary[col_name] = {
            "stattest": stattest,
            "drift_score": round(score, 6),
            "drift_detected": bool(detected),
        }
        if col_name == "predicted_category":
            g_pred_score.set(round(score, 6))
            g_pred_detected.set(detected)
        else:
            g_feat_score.labels(feature=col_name, stattest=stattest).set(round(score, 6))
            g_feat_detected.labels(feature=col_name).set(detected)

    if quality_macro_f1 is not None and quality_accuracy is not None:
        g_q_f1 = Gauge(
            "news_drift_quality_macro_f1",
            "Macro-F1 computed on delayed ground-truth labels",
            registry=registry,
        )
        g_q_acc = Gauge(
            "news_drift_quality_accuracy",
            "Accuracy computed on delayed ground-truth labels",
            registry=registry,
        )
        g_q_f1.set(round(quality_macro_f1, 4))
        g_q_acc.set(round(quality_accuracy, 4))

    push_to_gateway(pushgateway_url, job=job_name, registry=registry)

    summary = {
        "status": "completed",
        "timestamp_utc": ts_tag,
        "window_rows": len(cur_full),
        "share_of_drifted_columns": round(share_drifted, 4),
        "drifted_columns_count": drifted_count,
        "dataset_drift": bool(dataset_drift),
        "low_confidence_share": round(low_conf_share, 4),
        "quality_macro_f1": quality_macro_f1,
        "features": feature_summary,
        "html_report": str(html_path),
    }
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "Drift check completed: rows=%d, drifted_cols=%d/%d (share=%.4f), pushed to %s",
        len(cur_full),
        drifted_count,
        len(MONITORED_COLUMNS),
        share_drifted,
        pushgateway_url,
    )
    return summary


if __name__ == "__main__":
    run_drift_check()
