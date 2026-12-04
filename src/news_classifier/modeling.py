"""Модуль підготовки вибірки без витоку даних, інтеграції з Feast, бейзлайну та ML-пайплайну.

Забезпечує гібридне завантаження даних (із PostgreSQL або сирого JSONL-файлу),
приєднання віконних ознак авторів через point-in-time join у Feast, суворе
часове розбиття (Train / Validation / Test), навчання евристичного бейзлайну
на правилах та багатокласової моделі логістичної регресії.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from feast import FeatureStore
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import create_engine, text

logger = logging.getLogger(__name__)

TEXT_COL = "full_text"
NUMERIC_COLS = [
    "headline_len_chars",
    "headline_word_count",
    "desc_word_count",
    "uppercase_ratio",
    "has_author",
    "day_of_week",
    "is_weekend",
    "author_articles_30d",
    "author_avg_headline_len_30d",
]
CATEGORICAL_COLS = ["author_top_category_90d"]

KEYWORD_RULES: dict[str, tuple[str, ...]] = {
    "POLITICS": (
        "senate",
        "congress",
        "election",
        "trump",
        "obama",
        "gop",
        "democrat",
        "president",
    ),
    "WELLNESS": ("sleep", "meditation", "stress", "healthy", "workout", "fitness", "wellness"),
    "ENTERTAINMENT": ("movie", "album", "actor", "actress", "trailer", "celebrity", "hollywood"),
    "FOOD & DRINK": ("recipe", "recipes", "restaurant", "chef", "cocktail", "cooking", "dessert"),
    "SPORTS": ("nfl", "nba", "mlb", "olympics", "soccer", "football", "basketball", "coach"),
    "BUSINESS": ("wall street", "stock", "economy", "startup", "ceo", "market", "investor"),
    "TECH": ("apple", "google", "iphone", "android", "software", "cyber", "facebook", "twitter"),
    "TRAVEL": ("hotel", "airline", "airport", "vacation", "tourism", "flight", "travelers"),
    "PARENTING": ("toddler", "breastfeeding", "parenting", "newborn", "kids", "childcare"),
    "STYLE & BEAUTY": ("fashion", "makeup", "runway", "designer", "hairstyle", "skincare"),
    "CRIME": ("murder", "police", "arrested", "shooting", "prison", "suspect", "robbery"),
    "SCIENCE": ("nasa", "space", "planet", "galaxy", "species", "scientist", "climate"),
    "WEDDINGS": ("wedding", "bride", "groom", "bridal", "engagement", "marriage"),
    "DIVORCE": ("divorce", "ex-husband", "ex-wife", "alimony", "custody"),
    "RELIGION": ("church", "pope", "catholic", "muslim", "christian", "prayer", "faith"),
    "MONEY": ("credit card", "retirement", "mortgage", "savings", "debt", "tax"),
}


class KeywordRuleBaseline:
    """Евристичний класифікатор на основі ключових слів із фолбеком на найчастіший клас.

    Під час навчання запам'ятовує найпоширенішу рубрику в навчальній вибірці.
    Під час прогнозування перевіряє наявність слів-маркерів у тексті статті:
    якщо збіг знайдено — повертає відповідну категорію, інакше — найчастіший клас.
    """

    def __init__(self, rules: dict[str, tuple[str, ...]] | None = None) -> None:
        """Ініціалізує словник правил та значення класу за замовчуванням."""
        self.rules = rules or KEYWORD_RULES
        self.majority_class_: str = "POLITICS"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> KeywordRuleBaseline:
        """Визначає найчастіший клас виключно за мітками навчальної вибірки (Train)."""
        self.majority_class_ = str(y.value_counts().index[0])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Прогнозує категорію для кожного тексту за першим знайденим ключовим словом."""
        texts = X[TEXT_COL].fillna("").str.lower().tolist()
        preds: list[str] = []
        for text_val in texts:
            matched = self.majority_class_
            for category, keywords in self.rules.items():
                if any(kw in text_val for kw in keywords):
                    matched = category
                    break
            preds.append(matched)
        return np.array(preds, dtype=object)


def _resolve_host_db_url(project_root: Path) -> str | None:
    """Формує рядок підключення до PostgreSQL для запуску скрипта з хост-машини.

    Зчитує змінну середовища NEWS_DB_URL або параметри з файлу .env, замінюючи
    внутрішнє ім'я Docker-сервісу '@postgres:' на '@localhost:'. Якщо конфігурація
    відсутня — повертає None для переходу в автономний режим без БД.
    """
    env_url = os.environ.get("NEWS_DB_URL")
    if env_url:
        return env_url.replace("@postgres:", "@localhost:")

    dotenv_path = project_root / ".env"
    if not dotenv_path.exists():
        return None

    env_vars: dict[str, str] = {}
    for line in dotenv_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, val = stripped.split("=", 1)
        env_vars[key.strip()] = val.strip().strip('"').strip("'")

    if "NEWS_DB_URL" in env_vars:
        return env_vars["NEWS_DB_URL"].replace("@postgres:", "@localhost:")

    user = env_vars.get("POSTGRES_USER")
    password = env_vars.get("POSTGRES_PASSWORD")
    db_name = env_vars.get("POSTGRES_DB")
    if user and password and db_name:
        return f"postgresql+psycopg2://{user}:{password}@localhost:5432/{db_name}"
    return None


def _try_load_from_postgres(db_url: str | None) -> pd.DataFrame | None:
    """Намагається завантажити очищені статті за 2012–2016 роки з таблиці cleaned_news.

    Перевіряє доступність PostgreSQL (із таймаутом 3 с) та повноту часового діапазону.
    Якщо БД вимкнена або містить лише частковий зріз (наприклад, 2 тестові місяці),
    повертає None, щоб пайплайн зчитав повний сирий файл.
    """
    if not db_url:
        return None

    try:
        engine = create_engine(db_url, future=True, connect_args={"connect_timeout": 3})
        with engine.connect() as conn:
            stats = (
                conn.execute(
                    text(
                        "SELECT MIN(article_date) AS min_d, "
                        "MAX(article_date) AS max_d, COUNT(*) AS cnt FROM cleaned_news"
                    )
                )
                .mappings()
                .first()
            )

            if not stats or not stats["cnt"] or stats["min_d"] is None or stats["max_d"] is None:
                return None

            min_d = pd.to_datetime(stats["min_d"]).date()
            max_d = pd.to_datetime(stats["max_d"]).date()
            if min_d > date(2012, 1, 31) or max_d < date(2016, 12, 1):
                print(
                    f"   [DB] У cleaned_news завантажено лише зріз {min_d}..{max_d} "
                    "(неповний період 2012-2016), перемикаємось на raw_path."
                )
                return None

            df = pd.read_sql(
                text(
                    """
                    SELECT article_date, headline, short_description, category, author_id
                    FROM cleaned_news
                    WHERE article_date >= '2012-01-01'
                      AND article_date < '2017-01-01'
                    """
                ),
                conn,
            )
            df["article_date"] = pd.to_datetime(df["article_date"]).dt.date
            print(f"   [DB] Завантажено {len(df)} очищених записів із PostgreSQL (cleaned_news).")
            return df
    except Exception as exc:
        logger.debug("PostgreSQL unavailable or cleaned_news missing: %s", exc)
        return None


def load_cleaned_news(raw_path: Path, db_url: str | None = None) -> pd.DataFrame:
    """Завантажує очищений набір новин із PostgreSQL або напряму з сирого JSONL-файлу.

    При читанні з raw_path виконує ті самі правила очищення, що й ETL-задача
    transform_batch: відкидає поле link (захист від витоку міток через URL),
    відфільтровує порожні заголовки/дати та нормалізує першого автора у author_id.
    """
    project_root = raw_path.resolve().parent.parent.parent
    effective_db_url = db_url or _resolve_host_db_url(project_root)

    from_db = _try_load_from_postgres(effective_db_url)
    if from_db is not None:
        return from_db

    df = pd.read_json(raw_path, lines=True)
    df = df.drop(columns=["link"], errors="ignore")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).copy()
    df["article_date"] = df["date"].dt.date

    for col in ("headline", "short_description", "category", "authors"):
        df[col] = df[col].fillna("").astype(str).str.strip()

    df["category"] = df["category"].str.upper()
    df = df[(df["headline"] != "") & (df["category"] != "")].copy()

    def _first_author(raw: str) -> str:
        if not raw:
            return "__unknown__"
        first = raw.split(",")[0].strip().lower()
        return first if first else "__unknown__"

    df["author_id"] = df["authors"].map(_first_author)
    print(f"   [RAW] Завантажено та очищено {len(df)} записів із {raw_path.name}.")
    return df[["article_date", "headline", "short_description", "category", "author_id"]]


def _has_full_snapshot_coverage(snaps_df: pd.DataFrame) -> bool:
    """Перевіряє, чи покривають часові зрізи всі 60 місяців від 2012-02-01 до 2017-01-01."""
    if snaps_df.empty or "event_timestamp" not in snaps_df.columns:
        return False
    ts = pd.to_datetime(snaps_df["event_timestamp"], utc=True)
    min_d = ts.min().date()
    max_d = ts.max().date()
    unique_months = ts.dt.to_period("M").nunique()
    return min_d <= date(2012, 2, 1) and max_d >= date(2017, 1, 1) and unique_months >= 60


def _try_export_snapshots_from_postgres(db_url: str | None, parquet_path: Path) -> bool:
    """Експортує повну таблицю author_features із PostgreSQL у Parquet, якщо вона заповнена."""
    if not db_url:
        return False
    try:
        engine = create_engine(db_url, future=True, connect_args={"connect_timeout": 3})
        with engine.connect() as conn:
            full_df = pd.read_sql(
                text("SELECT * FROM author_features ORDER BY event_timestamp, author_id"),
                conn,
            )
        if not _has_full_snapshot_coverage(full_df):
            return False

        full_df["event_timestamp"] = pd.to_datetime(full_df["event_timestamp"], utc=True)
        full_df["created_at"] = pd.to_datetime(full_df["created_at"], utc=True)
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        full_df.to_parquet(parquet_path, engine="pyarrow", index=False, compression="snappy")
        print("   [Feast] Експортовано повні зрізи фіч із PostgreSQL (author_features).")
        return True
    except Exception as exc:
        logger.debug("Could not export author_features from PostgreSQL: %s", exc)
        return False


def _build_monthly_snapshots(df: pd.DataFrame, end_limit: date) -> pd.DataFrame:
    """Резервно генерує щомісячні віконні агрегати авторів у пам'яті без зазирання в майбутнє.

    Використовується лише тоді, коли Airflow проганявся на обмеженій кількості місяців.
    Для кожної межі місяця cursor обчислює статистику за попередні 30 та 90 днів
    (суворо article_date < cursor) і формує зріз у форматі Feast FeatureView.
    """
    min_d: date = df["article_date"].min()
    cursor = date(min_d.year, min_d.month, 1)
    snapshots: list[pd.DataFrame] = []

    work = df.copy()
    work["headline_len"] = work["headline"].str.len()

    while cursor <= end_limit:
        start_90d = cursor - timedelta(days=90)
        start_30d = cursor - timedelta(days=30)
        win_90 = work[(work["article_date"] >= start_90d) & (work["article_date"] < cursor)]

        if not win_90.empty:
            global_avg = float(win_90["headline_len"].mean())
            authors = sorted(win_90["author_id"].unique().tolist())

            win_30 = win_90[win_90["article_date"] >= start_30d]
            stats_30 = win_30.groupby("author_id", as_index=True).agg(
                author_articles_30d=("headline", "count"),
                author_avg_headline_len_30d=("headline_len", "mean"),
            )

            cat_counts = (
                win_90.groupby(["author_id", "category"], as_index=False)
                .size()
                .sort_values(["author_id", "size", "category"], ascending=[True, False, True])
            )
            top_cat = cat_counts.drop_duplicates(subset=["author_id"]).set_index("author_id")[
                "category"
            ]

            snap = pd.DataFrame({"author_id": authors}).merge(stats_30, on="author_id", how="left")
            snap["author_articles_30d"] = snap["author_articles_30d"].fillna(0).astype("int64")
            snap["author_avg_headline_len_30d"] = (
                snap["author_avg_headline_len_30d"].fillna(global_avg).astype("float64")
            )
            snap["author_top_category_90d"] = (
                snap["author_id"].map(top_cat).fillna("UNKNOWN").astype(str)
            )
            snap["event_timestamp"] = pd.Timestamp(cursor, tz="UTC")
            snap["feature_version"] = "v1"
            snap["created_at"] = pd.Timestamp.now(tz="UTC")
            snapshots.append(snap)

        cursor = (
            date(cursor.year + 1, 1, 1)
            if cursor.month == 12
            else date(cursor.year, cursor.month + 1, 1)
        )

    return pd.concat(snapshots, ignore_index=True)


def attach_feast_features(
    df: pd.DataFrame,
    feature_repo_dir: Path,
    parquet_path: Path,
    db_url: str | None = None,
) -> pd.DataFrame:
    """Збагачує статті ознаками запиту (request-time) та історичними фічами авторів із Feast.

    1. Перевіряє наявність повних зрізів у Parquet або PostgreSQL (за потреби добудовує).
    2. Ініціалізує реєстр Feast (feast apply), якщо registry.db ще не створено.
    3. Виконує point-in-time join (get_historical_features) за ключем author_id та датою статті.
    4. Розраховує текстові та календарні ознаки, доступні під час HTTP-запиту.
    """
    project_root = feature_repo_dir.resolve().parent
    effective_db_url = db_url or _resolve_host_db_url(project_root)

    has_parquet = False
    if parquet_path.exists():
        existing = pd.read_parquet(parquet_path)
        if _has_full_snapshot_coverage(existing):
            has_parquet = True
            print("   [Feast] Використано готові повні зрізи з author_features.parquet.")

    if not has_parquet:
        has_parquet = _try_export_snapshots_from_postgres(effective_db_url, parquet_path)

    if not has_parquet:
        print(
            "   [Feast] В Airflow/Parquet знайдено неповні зрізи; "
            "добудовуємо щомісячні зрізи за 2012-2016..."
        )
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        snaps = _build_monthly_snapshots(df, end_limit=date(2017, 1, 1))
        snaps.to_parquet(parquet_path, engine="pyarrow", index=False, compression="snappy")

    registry_path = parquet_path.parent / "registry.db"
    if not registry_path.exists():
        subprocess.run(
            [sys.executable, "-m", "feast", "-c", str(feature_repo_dir), "apply"],
            check=True,
        )

    work = df.reset_index(drop=True).copy()
    work["row_id"] = np.arange(len(work))
    work["event_timestamp"] = pd.to_datetime(work["article_date"], utc=True)

    store = FeatureStore(repo_path=str(feature_repo_dir))
    entity_df = work[["row_id", "author_id", "event_timestamp"]]

    joined = store.get_historical_features(
        entity_df=entity_df,
        features=[
            "author_stats:author_articles_30d",
            "author_stats:author_avg_headline_len_30d",
            "author_stats:author_top_category_90d",
            "author_stats:feature_version",
        ],
    ).to_df()

    merged = work.merge(
        joined.drop(columns=["author_id", "event_timestamp"]),
        on="row_id",
        how="left",
    )

    merged[TEXT_COL] = (merged["headline"] + " " + merged["short_description"]).str.strip()
    merged["headline_len_chars"] = merged["headline"].str.len().astype("float64")
    merged["headline_word_count"] = merged["headline"].str.split().str.len().astype("float64")
    merged["desc_word_count"] = merged["short_description"].str.split().str.len().astype("float64")
    upper_cnt = merged["headline"].str.count(r"[A-Z]")
    merged["uppercase_ratio"] = (upper_cnt / merged["headline_len_chars"].clip(lower=1)).astype(
        "float64"
    )
    merged["has_author"] = (merged["author_id"] != "__unknown__").astype("float64")
    dt_series = pd.to_datetime(merged["article_date"])
    merged["day_of_week"] = dt_series.dt.dayofweek.astype("float64")
    merged["is_weekend"] = (merged["day_of_week"] >= 5).astype("float64")

    return merged


def split_by_time(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Розбиває вибірку суворо хронологічно без перемішування (розділ 5.4 design.md).

    - Train: 2012-01-01 .. 2014-12-31
    - Validation: 2015-01-01 .. 2015-12-31
    - Test (Hold-out): 2016-01-01 .. 2016-12-31
    Перевіряє через assert відсутність перетину дат між вибірками.
    """
    train = df[(df["article_date"] >= date(2012, 1, 1)) & (df["article_date"] < date(2015, 1, 1))]
    val = df[(df["article_date"] >= date(2015, 1, 1)) & (df["article_date"] < date(2016, 1, 1))]
    test = df[(df["article_date"] >= date(2016, 1, 1)) & (df["article_date"] < date(2017, 1, 1))]

    if train.empty or val.empty or test.empty:
        raise ValueError("Один із часових зрізів (Train/Val/Test) порожній.")

    assert train["article_date"].max() < val["article_date"].min()
    assert val["article_date"].max() < test["article_date"].min()
    return train.copy(), val.copy(), test.copy()


def impute_author_fallbacks(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Заповнює пропуски для нових авторів (холодний старт) статистикою виключно з Train.

    Після point-in-time join у Feast автори без попередньої історії або з вичерпаним
    TTL (90 днів) мають значення NaN. Середня довжина заголовка обчислюється лише на
    Train, щоб уникнути витоку статистики з Validation та Test.
    """
    train_mean_len = float(train_df["author_avg_headline_len_30d"].dropna().mean())
    if np.isnan(train_mean_len):
        train_mean_len = float(train_df["headline_len_chars"].mean())

    result: list[pd.DataFrame] = []
    for part in (train_df, val_df, test_df):
        copy_df = part.copy()
        copy_df["author_articles_30d"] = copy_df["author_articles_30d"].fillna(0).astype("float64")
        copy_df["author_avg_headline_len_30d"] = (
            copy_df["author_avg_headline_len_30d"].fillna(train_mean_len).astype("float64")
        )
        copy_df["author_top_category_90d"] = (
            copy_df["author_top_category_90d"].fillna("UNKNOWN").astype(str)
        )
        result.append(copy_df)

    return result[0], result[1], result[2]


def build_ml_pipeline(max_features: int = 25000, c_reg: float = 2.0) -> Pipeline:
    """Створює єдиний scikit-learn Pipeline для навчання та інференсу (розділ 5.3 design.md).

    Поєднує три гілки перетворень у ColumnTransformer:
    - TfidfVectorizer (1–2 грами, sublinear_tf) для об'єднаного тексту заголовка й опису;
    - StandardScaler для 9 числових текстових, часових та авторських ознак;
    - OneHotEncoder для улюбленої рубрики автора за 90 днів;
    після чого навчає багатокласову LogisticRegression із балансуванням ваг класів.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "text",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=max_features,
                    sublinear_tf=True,
                ),
                TEXT_COL,
            ),
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )
    clf = LogisticRegression(
        C=c_reg,
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    return Pipeline(steps=[("features", preprocessor), ("clf", clf)])


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Обчислює основну (Macro-F1) та допоміжні (Weighted-F1, Accuracy) метрики якості."""
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
    }
