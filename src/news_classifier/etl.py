import logging
import os
from datetime import timedelta

import pandas as pd
from sqlalchemy import create_engine, inspect, text

logger = logging.getLogger(__name__)


def extract_batch(
    start_date,
    finish_date,
    input_path="/opt/airflow/data/raw/News_Category_Dataset_v3.json",
    output_dir: str = "/opt/airflow/data/processed/staging",
) -> str:
    """
    Читає News_Category_Dataset_v3.json (JSON Lines), робить зріз по датах
    (start_date, finish_date] і зберігає у parquet.
    Рядки з некоректною датою (errors="coerce" → NaT) не потрапляють
    у зріз і не з'являються в parquet.
    Повертає повний шлях до створеного файлу.
    """
    start_ts = pd.Timestamp(start_date)
    finish_ts = pd.Timestamp(finish_date)

    df = pd.read_json(input_path, lines=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    mask = (df["date"] >= start_ts) & (df["date"] < finish_ts)
    df_batch = df.loc[mask].copy()
    os.makedirs(output_dir, exist_ok=True)

    if df_batch.empty:
        raise ValueError(
            f"Порожній зріз {start_ts.date()}..{finish_ts.date()} — "
            f"перевірте вхідні дати або {input_path}"
        )

    output_path = os.path.join(
        output_dir,
        f"{start_ts.date()}_{finish_ts.date()}_extracted.parquet",
    )

    df_batch.to_parquet(
        output_path,
        engine="pyarrow",  # або "fastparquet"
        index=False,
        compression="snappy",
    )

    return output_path


def validate_batch(extracted_path, start_date, end_date) -> str:
    """
    Валідує staging-паркет від extract_batch.

    Перевірки:
      - колонки == {link, headline, category, short_description, authors, date};
      - len(df) > 0;
      - немає NaT у 'date';
      - усі дати в (start_date, end_date] — та сама семантика, що в extract_batch;
      - 'category' — 0% порожніх;
      - 'headline' — <= 5% порожніх.

    Повертає extracted_path, якщо все ОК; інакше raise ValueError.
    """
    df = pd.read_parquet(extracted_path)
    expected = ["link", "headline", "category", "short_description", "authors", "date"]
    is_valid = set(df.columns) == set(expected)

    if not is_valid:
        raise ValueError(
            f"Неправильний набір колонок. Очікувались: {expected}, отримані: {list(df.columns)}"
        )

    if len(df) == 0:
        raise ValueError("Кількість рядків 0")

    dates = pd.to_datetime(df["date"], errors="coerce")
    if dates.isna().any():
        bad_rows = df.index[dates.isna()].tolist()
        raise ValueError(f"Знайдено биті або порожні дати (NaT) у рядках: {bad_rows}")

    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    out_of_bounds = (dates < start_dt) | (dates >= end_dt)

    if out_of_bounds.any():
        bad_dates = dates[out_of_bounds].tolist()
        sample = bad_dates[:10]
        raise ValueError(
            f"Дати виходять за межі ({start_date}, {end_date}]: "
            f"{len(bad_dates)} шт., напр. {sample}"
        )

    # Допоміжна функція: вважає порожніми NaN, None, "" та рядки з одних пробілів
    def is_empty(series: pd.Series) -> pd.Series:
        return series.isna() | series.astype("string").str.strip().eq("")

    cat_empty_count = is_empty(df["category"]).sum()
    if cat_empty_count > 0:
        raise ValueError(
            f"Колонка 'category' містить порожні значення ({cat_empty_count} шт.), очікується 0%."
        )

    headline_null_rate = is_empty(df["headline"]).mean()
    if headline_null_rate > 0.05:
        raise ValueError(
            f"Частка порожніх значень у 'headline' становить"
            f"{headline_null_rate:.2%}, що більше ліміту 5%."
        )
    return extracted_path


def transform_batch(validated_path, start_date, end_date) -> str:
    """
    Читає validated-паркет, очищає та приводить до цільової схеми cleaned_news,
    зберігає у transformed-паркет.

    Трансформації:
      - видаляє 'link' (захист від data leakage);
      - NaN у текстових полях → "", плюс .strip();
      - 'category' → .upper();
      - відкидає рядки з порожнім 'headline';
      - 'date' → 'article_date' (datetime.date);
      - 'author_id' — перший автор до коми, .strip().lower(), або "__unknown__";
      - додає 'batch_month' — YYYY-MM місяця, до якого належить батч (з end_date)
        і 'loaded_at' (UTC, naive).

    Повертає шлях до створеного transformed parquet.
    """
    df = pd.read_parquet(validated_path)

    # 1. link — геть (data leakage)
    df = df.drop(columns=["link"], errors="ignore")

    # 2. Текстові поля: NaN → "" і strip
    text_cols = ["headline", "short_description", "category", "authors"]
    for col in text_cols:
        df[col] = df[col].fillna("").astype("string").str.strip()

    # 3. category → UPPER
    df["category"] = df["category"].str.upper()

    # 4. Відкинути порожні headline (після strip)
    before = len(df)
    df = df[df["headline"] != ""].copy()
    dropped = before - len(df)
    if df.empty:
        raise ValueError(
            f"Після видалення порожніх headline не лишилось рядків (відкинуто {dropped} з {before})"
        )

    # 5. date → article_date (тип datetime.date)
    df["article_date"] = pd.to_datetime(df["date"]).dt.date
    df = df.drop(columns=["date"])

    # 6. author_id
    def _first_author(raw: str) -> str:
        if not raw:
            return "__unknown__"
        first = raw.split(",")[0].strip().lower()
        return first if first else "__unknown__"

    df["author_id"] = df["authors"].map(_first_author)

    # 7. batch_month з article_date
    df["batch_month"] = pd.Timestamp(start_date).strftime("%Y-%m")

    # 8. loaded_at — UTC, naive (щоб PostgreSQL TIMESTAMP без сюрпризів)
    df["loaded_at"] = pd.Timestamp.now(tz="UTC").tz_localize(None)

    # 9. Фіксований набір колонок
    target_cols = [
        "article_date",
        "headline",
        "short_description",
        "category",
        "authors",
        "author_id",
        "batch_month",
        "loaded_at",
    ]
    df = df[target_cols]

    # 10. Зберегти
    output_dir = "/opt/airflow/data/processed/staging"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(
        output_dir,
        f"{pd.Timestamp(start_date).date()}_{pd.Timestamp(end_date).date()}_transformed.parquet",
    )

    df.to_parquet(
        output_path,
        engine="pyarrow",
        index=False,
        compression="snappy",
    )

    return output_path


_DDL_TABLE = """
CREATE TABLE IF NOT EXISTS cleaned_news (
    id              BIGSERIAL PRIMARY KEY,
    article_date    DATE         NOT NULL,
    headline        TEXT         NOT NULL,
    short_description TEXT,
    category        VARCHAR(64)  NOT NULL,
    authors         TEXT,
    author_id       TEXT         NOT NULL,
    batch_month     VARCHAR(7)   NOT NULL,
    loaded_at       TIMESTAMP    NOT NULL
);
"""

_DDL_INDEX = """
CREATE INDEX IF NOT EXISTS idx_cleaned_news_article_date
    ON cleaned_news (article_date);
"""


def load_batch(transformed_path, start_date, end_date) -> dict:
    """
    Ідемпотентно завантажує transformed-паркет у PostgreSQL (cleaned_news).

    В одній транзакції:
      1) DELETE FROM cleaned_news WHERE article_date > :start AND article_date <= :end;
      2) INSERT свіжі рядки з df (append);
      3) COUNT(*) за інтервал + COUNT(*) по всій таблиці.

    Границі (start, end] — та сама семантика, що в extract_batch.

    Повертає dict зі статистикою для quality_check_batch.
    """
    db_url = os.environ["NEWS_DB_URL"]
    engine = create_engine(db_url, future=True)

    df = pd.read_parquet(transformed_path)
    start_d = pd.Timestamp(start_date).date()
    end_d = pd.Timestamp(end_date).date()

    # DDL — окремою транзакцією (не критично, але чистіше)
    with engine.begin() as conn:
        conn.execute(text(_DDL_TABLE))
        conn.execute(text(_DDL_INDEX))

    # Основна транзакція: delete + insert + counts
    with engine.begin() as conn:
        # (1) прибираємо старі рядки за інтервал (start, end]
        deleted = conn.execute(
            text("DELETE FROM cleaned_news WHERE article_date >= :start AND article_date < :end"),
            {"start": start_d, "end": end_d},
        ).rowcount

        # (2) вставляємо свіжі
        df.to_sql(
            "cleaned_news",
            conn,
            if_exists="append",
            index=False,
            method="multi",
            chunksize=1000,
        )

        # (3) статистика — той самий інтервал, що й DELETE
        interval_rows = conn.execute(
            text(
                "SELECT COUNT(*) FROM cleaned_news "
                "WHERE article_date >= :start AND article_date < :end"
            ),
            {"start": start_d, "end": end_d},
        ).scalar_one()

        total_rows = conn.execute(text("SELECT COUNT(*) FROM cleaned_news")).scalar_one()

    stats = {
        "start_date": str(start_d),
        "end_date": str(end_d),
        "expected_rows": int(len(df)),
        "deleted_rows": int(deleted),
        "interval_rows": int(interval_rows),
        "total_rows": int(total_rows),
    }
    logger.info("load_batch done: %s", stats)
    return stats


def quality_check_batch(load_stats) -> dict:
    """
    Перевіряє таблицю cleaned_news після load_batch.

    Перевірки:
      1. У cleaned_news немає колонки 'link'.
      2. interval_rows > 0 і == expected_rows (з load_stats).
      3. Немає порожніх headline / category за інтервал.
      4. Немає headline з довжиною <= 0 символів за інтервал.
      5. category повністю у верхньому регістрі (upper_ratio == 1).

    На будь-який фейл — raise ValueError.
    На успіх — лог + dict зі статистикою.
    """
    start_d = pd.Timestamp(load_stats["start_date"]).date()
    end_d = pd.Timestamp(load_stats["end_date"]).date()
    expected = int(load_stats["expected_rows"])

    db_url = os.environ["NEWS_DB_URL"]
    engine = create_engine(db_url, future=True)

    # Інтервал має збігатися з load_batch: (start, end]
    interval_cond = "article_date >= :start AND article_date < :end"
    params = {"start": start_d, "end": end_d}

    # 1. Немає колонки 'link'
    insp = inspect(engine)
    columns = [c["name"] for c in insp.get_columns("cleaned_news")]
    if "link" in columns:
        raise ValueError(f"У cleaned_news знайдено заборонену колонку 'link'. Колонки: {columns}")

    with engine.connect() as conn:
        # 2. Кількість рядків за інтервал
        interval_rows = conn.execute(
            text(f"SELECT COUNT(*) FROM cleaned_news WHERE {interval_cond}"),
            params,
        ).scalar_one()

        if interval_rows == 0:
            raise ValueError(f"У cleaned_news 0 рядків за інтервал ({start_d}, {end_d}]")
        if interval_rows != expected:
            raise ValueError(
                f"interval_rows={interval_rows} != expected_rows={expected}. "
                f"Можлива часткова вставка або зайві рядки в інтервалі."
            )

        # 3. Порожні headline / category
        empty_headline = conn.execute(
            text(
                f"SELECT COUNT(*) FROM cleaned_news "
                f"WHERE {interval_cond} "
                f"  AND (headline IS NULL OR TRIM(headline) = '')"
            ),
            params,
        ).scalar_one()
        if empty_headline > 0:
            raise ValueError(f"Порожніх headline за інтервал: {empty_headline} шт.")

        empty_category = conn.execute(
            text(
                f"SELECT COUNT(*) FROM cleaned_news "
                f"WHERE {interval_cond} "
                f"  AND (category IS NULL OR TRIM(category) = '')"
            ),
            params,
        ).scalar_one()
        if empty_category > 0:
            raise ValueError(f"Порожніх category за інтервал: {empty_category} шт.")

        # 4. headline_len_chars <= 0
        short_headline = conn.execute(
            text(
                f"SELECT COUNT(*) FROM cleaned_news "
                f"WHERE {interval_cond} "
                f"  AND LENGTH(TRIM(headline)) <= 0"
            ),
            params,
        ).scalar_one()
        if short_headline > 0:
            raise ValueError(f"headline з довжиною <= 0: {short_headline} шт.")

        # 5. category — усі у верхньому регістрі (upper_ratio == 1)
        non_upper_category = conn.execute(
            text(
                f"SELECT COUNT(*) FROM cleaned_news "
                f"WHERE {interval_cond} "
                f"  AND category <> UPPER(category)"
            ),
            params,
        ).scalar_one()
        if non_upper_category > 0:
            raise ValueError(f"category не у верхньому регістрі: {non_upper_category} шт.")

        # Додатково — середній upper_ratio headline (для логу, не для фейлу)
        upper_ratio_avg = conn.execute(
            text(
                f"""
                SELECT AVG(
                    (LENGTH(headline)
                     - LENGTH(REGEXP_REPLACE(headline, '[A-Z]', '', 'g')))
                    ::float / NULLIF(LENGTH(headline), 0)
                )
                FROM cleaned_news
                WHERE {interval_cond}
                """
            ),
            params,
        ).scalar()

    result = {
        "ok": True,
        "start_date": str(start_d),
        "end_date": str(end_d),
        "expected_rows": expected,
        "interval_rows": int(interval_rows),
        "total_rows": load_stats.get("total_rows"),
        "uppercase_ratio_avg": float(upper_ratio_avg or 0.0),
    }
    logger.info("quality_check_batch OK: %s", result)
    return result


_DDL_FEATURE_TABLE = """
CREATE TABLE IF NOT EXISTS author_features (
    author_id                   TEXT             NOT NULL,
    event_timestamp             TIMESTAMPTZ      NOT NULL,
    author_articles_30d         INTEGER          NOT NULL,
    author_avg_headline_len_30d DOUBLE PRECISION NOT NULL,
    author_top_category_90d     VARCHAR(64)      NOT NULL,
    feature_version             VARCHAR(16)      NOT NULL,
    created_at                  TIMESTAMPTZ      NOT NULL,
    PRIMARY KEY (author_id, event_timestamp, feature_version)
);
"""


def build_feature_table(
    start_date: str,
    end_date: str,
    feature_version: str = "v1",
    parquet_path: str = "/opt/airflow/data/features/author_features.parquet",
) -> dict:
    """
    Ідемпотентно обчислює віконні ознаки авторів станом на кінець батчу (end_date)
    суворо без зазирання в майбутнє (article_date < end_date), оновлює таблицю
    author_features у PostgreSQL та експортує зріз у Parquet для Feast.
    """
    db_url = os.environ["NEWS_DB_URL"]
    engine = create_engine(db_url, future=True)

    end_ts = pd.Timestamp(end_date, tz="UTC")
    end_d = end_ts.date()
    start_90d = end_d - timedelta(days=90)
    start_30d = end_d - timedelta(days=30)

    query = text(
        """
        SELECT article_date, headline, category, author_id
        FROM cleaned_news
        WHERE article_date >= :start_90d
          AND article_date < :end_d
        """
    )

    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params={"start_90d": start_90d, "end_d": end_d})

    if df.empty:
        raise ValueError(f"У cleaned_news немає даних до {end_d} для побудови таблиці фіч.")

    df["article_date"] = pd.to_datetime(df["article_date"]).dt.date
    df["headline_len"] = df["headline"].fillna("").str.len()
    global_avg_len = float(df["headline_len"].mean())

    authors = sorted(df["author_id"].dropna().unique().tolist())

    df_30d = df[df["article_date"] >= start_30d]
    stats_30d = df_30d.groupby("author_id", as_index=True).agg(
        author_articles_30d=("headline", "count"),
        author_avg_headline_len_30d=("headline_len", "mean"),
    )

    cat_counts = (
        df.groupby(["author_id", "category"], as_index=False)
        .size()
        .sort_values(["author_id", "size", "category"], ascending=[True, False, True])
    )
    top_cat_90d = cat_counts.drop_duplicates(subset=["author_id"]).set_index("author_id")[
        "category"
    ]

    features_df = pd.DataFrame({"author_id": authors})
    features_df = features_df.merge(stats_30d, on="author_id", how="left")
    features_df["author_articles_30d"] = (
        features_df["author_articles_30d"].fillna(0).astype("int64")
    )
    features_df["author_avg_headline_len_30d"] = (
        features_df["author_avg_headline_len_30d"].fillna(global_avg_len).astype("float64")
    )
    features_df["author_top_category_90d"] = (
        features_df["author_id"].map(top_cat_90d).fillna("UNKNOWN").astype(str)
    )
    features_df["event_timestamp"] = end_ts
    features_df["feature_version"] = feature_version
    features_df["created_at"] = pd.Timestamp.now(tz="UTC")

    with engine.begin() as conn:
        conn.execute(text(_DDL_FEATURE_TABLE))
        conn.execute(
            text(
                "DELETE FROM author_features WHERE event_timestamp = :ts AND feature_version = :ver"
            ),
            {"ts": end_ts.to_pydatetime(), "ver": feature_version},
        )
        features_df.to_sql(
            "author_features",
            conn,
            if_exists="append",
            index=False,
            method="multi",
            chunksize=1000,
        )
        full_df = pd.read_sql(
            text("SELECT * FROM author_features ORDER BY event_timestamp, author_id"),
            conn,
        )

    full_df["event_timestamp"] = pd.to_datetime(full_df["event_timestamp"], utc=True)
    full_df["created_at"] = pd.to_datetime(full_df["created_at"], utc=True)

    os.makedirs(os.path.dirname(parquet_path), exist_ok=True)
    full_df.to_parquet(parquet_path, engine="pyarrow", index=False, compression="snappy")

    result = {
        "event_timestamp": str(end_ts),
        "feature_version": feature_version,
        "batch_authors": int(len(features_df)),
        "total_feature_rows": int(len(full_df)),
        "parquet_path": parquet_path,
    }
    logger.info("build_feature_table done: %s", result)
    return result
