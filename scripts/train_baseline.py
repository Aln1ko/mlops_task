"""Скрипт порівняння бейзлайну на правилах та ML-моделі на розбитті без витоку даних.

Послідовно завантажує очищені новини, приєднує віконні ознаки авторів через Feast
(point-in-time join), ділить датасет за часом (2012–2014 / 2015 / 2016), навчає
KeywordRuleBaseline та LogisticRegression, зберігає JSON-звіт із метриками та
виводить у консоль готову Markdown-таблицю для документації.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from news_classifier.modeling import (  # noqa: E402
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    TEXT_COL,
    KeywordRuleBaseline,
    attach_feast_features,
    build_ml_pipeline,
    evaluate_predictions,
    impute_author_fallbacks,
    load_cleaned_news,
    split_by_time,
)

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "News_Category_Dataset_v3.json"
FEATURE_REPO_DIR = PROJECT_ROOT / "feature_repo"
PARQUET_PATH = PROJECT_ROOT / "data" / "features" / "author_features.parquet"
METRICS_OUT_PATH = PROJECT_ROOT / "data" / "processed" / "baseline_metrics.json"


def main() -> None:
    """Запускає повний цикл підготовки вибірки, навчання двох моделей та оцінки метрик."""
    print("1. Завантаження та очищення даних (без поля link)...")
    raw_df = load_cleaned_news(RAW_DATA_PATH)

    print("2. Приєднання історичних ознак авторів через Feast (point-in-time join)...")
    df = attach_feast_features(
        raw_df,
        feature_repo_dir=FEATURE_REPO_DIR,
        parquet_path=PARQUET_PATH,
    )

    print("3. Часове розбиття без витоку даних (Train 2012-2014 | Val 2015 | Test 2016)...")
    train_df, val_df, test_df = split_by_time(df)
    train_df, val_df, test_df = impute_author_fallbacks(train_df, val_df, test_df)

    feature_cols = [TEXT_COL, *NUMERIC_COLS, *CATEGORICAL_COLS]
    X_train, y_train = train_df[feature_cols], train_df["category"]
    X_val, y_val = val_df[feature_cols], val_df["category"]
    X_test, y_test = test_df[feature_cols], test_df["category"]

    print(
        f"   Розміри вибірок: Train={len(train_df)}, Validation={len(val_df)}, Test={len(test_df)}"
    )

    print("4. Навчання та оцінка Rule-based Baseline (Keyword + Majority Class)...")
    baseline = KeywordRuleBaseline().fit(X_train, y_train)
    base_train = evaluate_predictions(y_train, baseline.predict(X_train))
    base_val = evaluate_predictions(y_val, baseline.predict(X_val))
    base_test = evaluate_predictions(y_test, baseline.predict(X_test))

    print("5. Навчання та оцінка ML-моделі (TF-IDF + Feast features + Logistic Regression)...")
    ml_model = build_ml_pipeline(max_features=25000, c_reg=2.0).fit(X_train, y_train)
    ml_train = evaluate_predictions(y_train, ml_model.predict(X_train))
    ml_val = evaluate_predictions(y_val, ml_model.predict(X_val))
    ml_test = evaluate_predictions(y_test, ml_model.predict(X_test))

    report = {
        "split": {
            "train": {"period": "2012-01-01..2014-12-31", "rows": len(train_df)},
            "validation": {"period": "2015-01-01..2015-12-31", "rows": len(val_df)},
            "test": {"period": "2016-01-01..2016-12-31", "rows": len(test_df)},
        },
        "rule_baseline": {"train": base_train, "validation": base_val, "test": base_test},
        "logistic_regression": {"train": ml_train, "validation": ml_val, "test": ml_test},
    }
    METRICS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    rows = [
        ("Rule-based Baseline (Keywords)", "Train (2012-2014)", base_train, False),
        ("ML Baseline (TF-IDF + Feast + LogReg)", "Train (2012-2014)", ml_train, True),
        ("Rule-based Baseline (Keywords)", "Validation (2015)", base_val, False),
        ("ML Baseline (TF-IDF + Feast + LogReg)", "Validation (2015)", ml_val, True),
        ("Rule-based Baseline (Keywords)", "Test (2016)", base_test, False),
        ("ML Baseline (TF-IDF + Feast + LogReg)", "Test (2016)", ml_test, True),
    ]

    # 1. Вирівняна таблиця для зручного перегляду в консолі
    sep = "+" + "-" * 39 + "+" + "-" * 19 + "+" + "-" * 12 + "+" + "-" * 13 + "+" + "-" * 10 + "+"
    header = (
        f"| {'Модель':<37} | {'Вибірка':<17} "
        f"| {'Macro-F1':>10} | {'Weighted-F1':>11} | {'Accuracy':>8} |"
    )
    print("\n=== Зведена таблиця метрик (консольний вигляд) ===")
    print(sep)
    print(header)
    print(sep)
    for idx, (model_name, split_name, metrics, _) in enumerate(rows):
        print(
            f"| {model_name:<37} | {split_name:<17} "
            f"| {metrics['macro_f1']:>10.4f} | {metrics['weighted_f1']:>11.4f} "
            f"| {metrics['accuracy']:>8.4f} |"
        )
        if idx % 2 == 1:
            print(sep)

    # 2. Сира Markdown-таблиця для копіювання в README.md
    print("\n=== Markdown-таблиця для копіювання в README.md ===")
    print("| Модель | Вибірка | Macro-F1 (основна) | Weighted-F1 | Accuracy |")
    print("| --- | --- | ---: | ---: | ---: |")
    for model_name, split_name, metrics, is_ml in rows:
        macro_str = f"**{metrics['macro_f1']:.4f}**" if is_ml else f"{metrics['macro_f1']:.4f}"
        print(
            f"| {model_name} | {split_name} "
            f"| {macro_str} | {metrics['weighted_f1']:.4f} | {metrics['accuracy']:.4f} |"
        )


if __name__ == "__main__":
    main()
