# Dynamic News Classification System (MLOps)

Новинні платформи та медіаагрегатори щодня публікують тисячі нових статей, які потрібно оперативно розподіляти за тематичними рубриками для коректної навігації читачів і роботи рекомендаційних систем. Ручна категоризація погано масштабується, а статичні правила швидко застарівають через постійну появу нових подій, термінів і змін у мові новин (concept та data drift). У межах цього проєкту проєктується та реалізується наскрізна MLOps-система динамічної класифікації новин, яка автоматично визначає рубрику статті на основі її тексту та історичних ознак авторів. Для адаптації до нових тем і порівняння підходів система доповнюється LLM-компонентом із пошуком по базі новинних текстів (RAG). Бажаним результатом є надійна автоматична класифікація новин із контрольованою якістю, автоматичним виявленням дрифту даних та повною відтворюваністю всього життєвого циклу моделі — від збору даних до сервінгу в Kubernetes.

AI tools used: Google Gemini (архітектурне обговорення, FinOps-аналіз AWS, оформлення Mermaid-діаграм і шаблонів конфігурації репозиторію).

## Швидкий старт

```bash
make setup
make lint
```

## Lab 1 — Maturity Scorecard

| Вимога Lab 1 | Статус | Артефакт / Підтвердження |
| --- | --- | --- |
| Вибір кейсу та датасету з чеклістом (4 пункти) | Виконано | [`docs/design.md` (розділ 5.2)](docs/design.md) |
| Повний дизайн-документ (розділи 1–7 без пропусків) | Виконано | [`docs/design.md`](docs/design.md) |
| 3-рівневі метрики успіху та 7 NFR | Виконано | [`docs/design.md` (розділи 3–4)](docs/design.md) |
| Постановка ML-задачі, таблиця фіч (serving time), HITL | Виконано | [`docs/design.md` (розділ 5)](docs/design.md) |
| 3 архітектурні діаграми (Context, 7-Layer із 3 точками, Local vs Cloud) | Виконано | [`docs/design.md` (розділ 6.1)](docs/design.md) |
| Технічний стек, безпека, моніторинг, контракти та ризики | Виконано | [`docs/design.md` (розділи 6.2–6.9)](docs/design.md) |
| Оцінка вартості в хмарі (AWS Pricing Calculator: Enterprise vs Lean) | Виконано | [`docs/design.md` (розділ 6.7)](docs/design.md) |
| Зафіксоване Python-оточення (`uv`) | Виконано | [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock) |
| Автоматизація команд (`make setup`, `make lint`) | Виконано | [`Makefile`](Makefile) |
| Локальна перевірка перед комітом (`pre-commit` + `ruff`) | Виконано | [`.pre-commit-config.yaml`](.pre-commit-config.yaml) |
| CI-пайплайн на GitHub Actions (лінт на кожен `push`) | Виконано | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |

## Lab 2 — Maturity Scorecard

| Вимога Lab 2 | Статус | Артефакт / Підтвердження |
| --- | --- | --- |
| Оновлений дизайн-документ (розділи 5.2–5.4, 6.1, 7.2 із реальними джерелами, DVC-хешем та результатами MLflow) | Виконано | [`docs/design.md`](docs/design.md), [`docs/images/diagram2_7layer.png`](docs/images/diagram2_7layer.png) |
| Версіонування сирих даних у DVC із remote-сховищами (`minio`, `dagshub`) без секретів у Git + checksum | Виконано | [`.dvc/config`](.dvc/config), [`data/raw/News_Category_Dataset_v3.json.dvc`](data/raw/News_Category_Dataset_v3.json.dvc) |
| Оркестрований ETL-пайплайн в Apache Airflow 3 (`extract → validate → transform → load → quality_check → build_features`) | Виконано | [`dags/news_etl_dag.py`](dags/news_etl_dag.py), [`src/news_classifier/etl.py`](src/news_classifier/etl.py), [`docker/airflow/Dockerfile`](docker/airflow/Dockerfile) |
| Коректна робота з інтервалами Airflow 3 (`CronDataIntervalTimetable`), доказ ідемпотентності та тест падіння quality gate зі скріншотами | Виконано | [`dags/news_etl_dag.py`](dags/news_etl_dag.py), [`docs/images/airflow_success_1.png`](docs/images/airflow_success_1.png), [`docs/images/airflow_failed_1.png`](docs/images/airflow_failed_1.png) |
| Feature Table (`author_features`, `feature_version="v1"`), джерело кожної фічі на serving time та Feast point-in-time retrieval | Виконано | [`feature_repo/feature_store.yaml`](feature_repo/feature_store.yaml), [`feature_repo/features.py`](feature_repo/features.py), [`scripts/demo_feast_pit.py`](scripts/demo_feast_pit.py), [`docs/design.md`](docs/design.md) |
| Rule-based бейзлайн і ML-модель на часовому розбитті без витоку даних із порівнянням метрик | Виконано | [`src/news_classifier/modeling.py`](src/news_classifier/modeling.py), [`scripts/train_baseline.py`](scripts/train_baseline.py) |
| MLflow Server (PostgreSQL backend + MinIO artifacts) у Docker Compose, трекінг із lineage (DVC hash + Git SHA) та реєстрація `@champion` | Виконано | [`docker-compose.yml`](docker-compose.yml), [`docker/mlflow/Dockerfile`](docker/mlflow/Dockerfile), [`src/news_classifier/tracking.py`](src/news_classifier/tracking.py), [`scripts/train_mlflow.py`](scripts/train_mlflow.py) |
| Скрипт відтворення запуску за ідентифікаторами походження в межах допустимої похибки (`±0.005`) | Виконано | [`scripts/reproduce_run.py`](scripts/reproduce_run.py) |


## Lab 3 — Maturity Scorecard

| Вимога Lab 3 | Статус | Артефакт / Підтвердження |
| --- | --- | --- |
| Оновлений дизайн-документ (розділи 5.1–5.2, діаграма RAG у 6.1, виміряні ресурси та обґрунтування інференсу в 6.3 і 6.7, таблиця в 7.2) | Виконано | [`docs/design.md`](docs/design.md) |
| Постановка LLM-задачі (класифікація та RAG Q&A) і документування публічного корпусу (`15 000` статей / `15 107` чанків) | Виконано | [`docs/design.md` (розділи 5.1–5.2)](docs/design.md), [`configs/rag.yaml`](configs/rag.yaml) |
| Відстежуваний LLM baseline у MLflow із версіонованим файлом промпту, SHA-256 хешем і порівнянням за `Macro-F1` поруч із Lab 2 | Виконано | [`src/news_classifier/llm.py`](src/news_classifier/llm.py), [`scripts/run_llm_baseline.py`](scripts/run_llm_baseline.py), [`prompts/baseline_classify.txt`](prompts/baseline_classify.txt) |
| Відтворюваний RAG-конвеєр (`sentence-transformers` + `pgvector`), єдиний конфіг `configs/rag.yaml`, команда `make ingest` (`15 000` документів) та другий версіонований промпт | Виконано | [`configs/rag.yaml`](configs/rag.yaml), [`src/news_classifier/rag.py`](src/news_classifier/rag.py), [`scripts/ingest_rag.py`](scripts/ingest_rag.py), [`scripts/query_rag.py`](scripts/query_rag.py), [`prompts/rag_classify.txt`](prompts/rag_classify.txt), [`Makefile`](Makefile) |
| Оцінювальний набір із 25 перефразованих запитань, метрики пошуку (`Hit Rate@k`, `MRR@k`), `LLM-as-a-judge` із версіонованим промптом і таблиця варіювання `top_k` | Виконано | [`data/eval/rag_eval_set.json`](data/eval/rag_eval_set.json), [`scripts/generate_eval_set.py`](scripts/generate_eval_set.py), [`scripts/eval_rag.py`](scripts/eval_rag.py), [`prompts/rag_qa.txt`](prompts/rag_qa.txt), [`prompts/llm_judge.txt`](prompts/llm_judge.txt) |
| Вимірювання токенів (in/out), вартості (`$0.00` локально), затримок `p50`/`p95` (із холодним викликом) та обґрунтування вибору інференсу | Виконано | [`docs/design.md` (розділи 6.3, 6.7, 7.3)](docs/design.md), [`scripts/eval_rag.py`](scripts/eval_rag.py) |


## Версіонування даних (DVC) та локальна інфраструктура

### Типи remote-сховищ

У проєкті налаштовано два DVC remote-сховища (публічна конфігурація зафіксована у `.dvc/config`, облікові дані для запису зберігаються виключно локально у `.dvc/config.local` і не комітяться в Git):

| Remote | Тип сховища | URL / Призначення |
| --- | --- | --- |
| `dagshub` | Публічний HTTPS DVC remote (**DagsHub**) | `https://dagshub.com/Aln1ko/mlops_task.dvc` — публічне сховище для завантаження даних на чистому клоні без авторизації |
| `minio` *(default)* | Локальне S3-сумісне сховище (**MinIO / Silo** у Docker) | `s3://dvc-storage` (`http://localhost:9000`) — локальний S3-стенд для розробки |

### Завантаження даних на чистому клоні репозиторію

Для відтворення даних достатньо встановити залежності та виконати `dvc pull` із публічного remote (авторизація та запуск локального Docker для цього кроку не потрібні):

```bash
uv sync
uv run dvc pull -r dagshub
```

### Контрольні суми (Checksums)

| Файл | Розмір (байт) | SHA-256 | MD5 (DVC) |
| --- | ---: | --- | --- |
| `data/raw/News_Category_Dataset_v3.json` | `87295572` | `2CFC51FA4A82A96ECBE251FA383737AA1DEA2E0A517F61DECE633FCC25A4A065` | `bcd4791916daeac3fa5dc76786dd8bd5` |

Перевірка контрольної суми завантаженого файлу:

```bash
# Linux / macOS
sha256sum data/raw/News_Category_Dataset_v3.json
```

```powershell
# Windows (PowerShell)
Get-FileHash data/raw/News_Category_Dataset_v3.json -Algorithm SHA256
```

### Запуск локальної інфраструктури (PostgreSQL + MinIO + Airflow 3 + MLflow)

```bash
cp .env.example .env
docker compose up -d --build
```

Після запуску піднімаються:
- **PostgreSQL 16 із `pgvector`** (`localhost:5432`, бази `news_warehouse`, `airflow`, `mlflow`);
- **MinIO / Silo** — S3 API (`http://localhost:9000`) та веб-консоль (`http://localhost:9001`) із попередньо створеними бакетами `dvc-storage` і `mlflow-artifacts`;
- **Apache Airflow 3** (`http://localhost:8080`);
- **MLflow Tracking Server** (`http://localhost:5000`).

## Оркестрований ETL-пайплайн (Apache Airflow 3)

### Архітектура DAG та робота з інтервалами в Airflow 3

Пайплайн реалізовано у [`dags/news_etl_dag.py`](dags/news_etl_dag.py) (бізнес-логіка — у [`src/news_classifier/etl.py`](src/news_classifier/etl.py)) як послідовний граф із 6 задач (5 етапів ETL + побудова Feature Table):

1. **`extract`** (`extract_batch`) — зчитує сирий JSON Lines датасет, фільтрує статті за напіввідкритим інтервалом `[data_interval_start, data_interval_end)` та зберігає проміжний зріз у Parquet (`data/processed/staging/`).
2. **`validate`** (`validate_batch`) — виконує pre-load перевірку якості сирого батчу (відповідність схеми колонок, непорожній зріз, валідність і межі дат, `0%` порожніх значень у `category` та `≤ 5%` у `headline`).
3. **`transform`** (`transform_batch`) — видаляє поле `link` (захист від data leakage), нормалізує тексти та категорії (`UPPER`), виділяє `author_id` і додає службові поля `batch_month` та `loaded_at`.
4. **`load`** (`load_batch`) — ідемпотентно завантажує очищений батч у таблицю `cleaned_news` бази PostgreSQL (`news_warehouse`).
5. **`quality_check`** (`quality_check_batch`) — виконує post-load перевірку інваріантів безпосередньо в таблиці `cleaned_news` (відсутність колонки `link`, точний збіг кількості вставлених рядків за інтервал, відсутність порожніх `headline`/`category` та верхній регістр категорій).
6. **`build_features`** (`build_feature_table`) — ідемпотентно обчислює віконні ознаки авторів станом на кінець інтервалу (`feature_version="v1"`) у таблицю `author_features` (PostgreSQL) та оновлює `data/features/author_features.parquet` для Feast.

**Вибір механізму інтервалів у Airflow 3:**
У Airflow 3 стандартні cron-рядки на кшталт `@monthly` більше не формують вікно даних (`data_interval_start == data_interval_end`). Для коректної пакетної обробки історичних місячних зрізів у DAG явно використано **`CronDataIntervalTimetable("@monthly", timezone="UTC")`** із модуля `airflow.timetables.interval` (із додатковою підстраховкою `_resolve_interval` на випадок ручного запуску без інтервалу).

### Запуск пайплайну для конкретного часового інтервалу

Переконайтеся, що сирий датасет завантажено (`uv run dvc pull -r dagshub`) і контейнери запущені (`docker compose up -d --build`). Зніміть `news_etl_dag` із паузи в UI (`http://localhost:8080`) або через CLI та запустіть backfill за січень 2012 (`[2012-01-01, 2012-02-01)`):

```bash
docker compose exec airflow airflow dags unpause news_etl_dag
docker compose exec airflow airflow backfill create \
  --dag-id news_etl_dag \
  --from-date 2012-01-01T00:00:00Z \
  --to-date 2012-01-02T00:00:00Z
```

Перевірка завантажених даних у PostgreSQL:

```bash
docker compose exec -T postgres sh -c 'psql -U $POSTGRES_USER -d $POSTGRES_DB -c "SELECT batch_month, COUNT(*) FROM cleaned_news GROUP BY batch_month ORDER BY batch_month;"'
```

### Доказ ідемпотентності завантаження

Ідемпотентність реалізована у функції `load_batch` за патерном **delete-then-insert** в одній транзакції PostgreSQL: перед вставкою нових рядків виконується `DELETE FROM cleaned_news WHERE article_date >= :start AND article_date < :end`.

Для перевірки інтервал за січень 2012 (`2012-01-01` – `2012-02-01`) було запущено двічі (первинний запуск і повторний запуск того самого інтервалу):

| Запуск | Інтервал даних | Кількість рядків у `cleaned_news` | Статус |
| --- | --- | ---: | --- |
| Запуск 1 (первинне завантаження) | `2012-01-01` .. `2012-02-01` | `331` | Успішно, створено батч `2012-01` |
| Запуск 2 (повторний запуск того ж інтервалу) | `2012-01-01` .. `2012-02-01` | `331` | Ідемпотентно (`331 == 331`, дублікатів немає) |

### Перевірка якості даних (Quality Gate) та скріншоти з Airflow UI

**Як тестувалося падіння на «поганих» даних:**
1. Оригінальний файл `data/raw/News_Category_Dataset_v3.json` тимчасово збережено в резервну копію та підмінено тестовим батчем із 5 записів за березень 2012 (`2012-03-15`), де поля `headline` та `category` навмисно заповнені значеннями `null`.
2. Запущено DAG для інтервалу `2012-03-01` .. `2012-04-01`.
3. Задача `extract` сформувала staging-паркет (`success`), після чого задача перевірки якості **`validate` впала (`failed`)** з винятком `ValueError: Колонка 'category' містить порожні значення (5 шт.), очікується 0%`.
4. Наступні задачі (`transform`, `load`, `quality_check`) були заблоковані зі статусом `upstream_failed`, тому зіпсовані записи не потрапили в PostgreSQL (кількість рядків у `cleaned_news` залишилася незмінною — `331`), після чого оригінал датасету відновлено з перевіркою SHA-256.

**Граф успішного запуску (`2012-01-01` .. `2012-02-01`):**

![Успішний запуск ETL DAG в Airflow 3 (огляд)](docs/images/airflow_success_1.png)
![Успішний запуск ETL DAG в Airflow 3 (деталі графа)](docs/images/airflow_success_2.png)

**Граф запуску на «поганих» даних зі впалою перевіркою якості (`2012-03-01` .. `2012-04-01`):**

![Падіння перевірки якості в Airflow 3 (огляд)](docs/images/airflow_failed_1.png)
![Падіння перевірки якості в Airflow 3 (деталі графа)](docs/images/airflow_failed_2.png)

## Feature Store (Feast) та Point-in-Time Correctness

Окрема задача `build_features` у кінці ETL-пайплайну (`build_feature_table` у [`src/news_classifier/etl.py`](src/news_classifier/etl.py)) ідемпотентно розраховує віконні ознаки авторів (`author_articles_30d`, `author_avg_headline_len_30d`, `author_top_category_90d`) із версією `feature_version="v1"`, зберігає їх у таблицю `author_features` у PostgreSQL та оновлює `data/features/author_features.parquet`.

Опис сутності (`Entity("author")`) та представлення ознак (`FeatureView("author_stats")`) міститься у [`feature_repo/features.py`](feature_repo/features.py). Джерело значення кожної фічі на етапі прогнозу (serving time) зафіксовано у [`docs/design.md` (розділ 5.3)](docs/design.md).

### Ініціалізація та перевірка відсутності зазирання в майбутнє

Для формування щонайменше двох часових зрізів у `data/features/author_features.parquet` (за січень і лютий 2012) запустіть backfill на 2 місяці, після чого застосуйте схему Feast та виконайте перевірку point-in-time correctness:

```bash
docker compose exec airflow airflow backfill create \
  --dag-id news_etl_dag \
  --from-date 2012-01-01T00:00:00Z \
  --to-date 2012-02-02T00:00:00Z

uv run feast -c feature_repo apply
uv run python scripts/demo_feast_pit.py
```

**Два послідовні рядки у Feature Table (`t1 = 2012-02-01`, `t2 = 2012-03-01`):**

| author_id | event_timestamp | author_articles_30d | author_avg_headline_len_30d | author_top_category_90d | feature_version |
| --- | --- | ---: | ---: | --- | --- |
| `aaron anson` | `2012-02-01 00:00:00+00:00` | 1 | 21.000000 | `WELLNESS` | `v1` |
| `aaron anson` | `2012-03-01 00:00:00+00:00` | 0 | 53.712302 | `WELLNESS` | `v1` |

**Результат офлайн-вивантаження `get_historical_features` для проміжної мітки `2012-02-15 12:00:00+00:00` (повернуто саме попередній рядок `t1`, без зазирання в майбутній зріз `t2`):**

| author_id | event_timestamp | author_articles_30d | author_avg_headline_len_30d | author_top_category_90d | feature_version |
| --- | --- | ---: | ---: | --- | --- |
| `aaron anson` | `2012-02-15 12:00:00+00:00` | 1 | 21.0 | `WELLNESS` | `v1` |

## Бейзлайн та ML-модель (Leakage-Free Split)

Порівняння евристичного бейзлайну (`KeywordRuleBaseline` — правила за ключовими словами + резерв на найчастіший клас із `Train`) та базової ML-моделі (`TF-IDF + Feast features + LogisticRegression`) виконується на суворому хронологічному розбитті (`Train: 2012–2014`, `Validation: 2015`, `Test: 2016`) без поля `link` та з point-in-time приєднанням ознак авторів через Feast:

```bash
uv run python scripts/train_baseline.py
```

### Порівняння метрик (Rule-based vs. ML Baseline)

| Модель | Вибірка | Macro-F1 (основна) | Weighted-F1 | Accuracy |
| --- | --- | ---: | ---: | ---: |
| Rule-based Baseline (Keywords) | Train (2012–2014) | 0.1392 | 0.2738 | 0.3200 |
| ML Baseline (TF-IDF + Feast + LogReg) | Train (2012–2014) | **0.8653** | 0.8645 | 0.8631 |
| Rule-based Baseline (Keywords) | Validation (2015) | 0.0819 | 0.1813 | 0.1432 |
| ML Baseline (TF-IDF + Feast + LogReg) | Validation (2015) | **0.3971** | 0.6020 | 0.5791 |
| Rule-based Baseline (Keywords) | Test (2016) | 0.0853 | 0.2846 | 0.2570 |
| ML Baseline (TF-IDF + Feast + LogReg) | Test (2016) | **0.3493** | 0.5735 | 0.5533 |

**Аналіз результатів:** навчена ML-модель (`TF-IDF + Feast + LogisticRegression`) випереджає евристичний бейзлайн на правилах більш ніж у 4 рази за цільовою метрикою `Macro-F1` на обох позачасових зрізах (`0.3971` проти `0.0819` на Validation та `0.3493` проти `0.0853` на Test). Помітний розрив між якістю на `Train` (`0.8653`) та `Validation`/`Test` (`0.3971`/`0.3493`) зумовлений поєднанням перенавчання високорозмірної лінійної моделі (25 000 TF-IDF ознак при `C=2.0`) та природного часового зсуву розподілу рубрик (Label/Concept Drift) у HuffPost між лайфстайл-періодом 2012–2014 років і політичним циклом 2015–2016 років.

## Трекінг експериментів (MLflow), Model Registry та відтворюваність

Сервер трекінгу **MLflow** (`http://localhost:5000`) із **PostgreSQL** (`mlflow`) як backend store та **MinIO** (`http://localhost:9000`, консоль `http://localhost:9001`, бакет `mlflow-artifacts`) як S3-сховищем артефактів піднімається через Docker Compose:

```bash
docker compose up -d --build
```

### Запуск експериментів та реєстрація `@champion`

```bash
uv run python scripts/train_mlflow.py
```

Скрипт запускає 3 конфігурації `TF-IDF + Feast + LogisticRegression`, логує гіперпараметри (`c_reg`, `max_features`, `ngram_range`, `feature_version`), метрики (`train_*`, `val_*`, `test_*`), серіалізований `sklearn` Pipeline та ідентифікатори походження (**lineage**), після чого реєструє найкращий запуск за `val_macro_f1` у Model Registry з тегами lineage та аліасом `@champion`:

| Run Name | `c_reg` | `max_features` | `val_macro_f1` | `test_macro_f1` | Статус |
| --- | ---: | ---: | ---: | ---: | --- |
| `logreg-c2.0-vocab25k` | 2.0 | 25 000 | **0.3971** | **0.3493** | Зареєстровано як `@champion` (v1) |
| `logreg-c1.0-vocab30k` | 1.0 | 30 000 | 0.3962 | 0.3464 | — |
| `logreg-c0.5-vocab30k` | 0.5 | 30 000 | 0.3872 | 0.3408 | — |

Референсні ідентифікатори зареєстрованої моделі:
- **Модель у Model Registry:** `news-category-classifier` (версія `1`, аліас **`champion`**)
- **DVC Data Hash (`data/raw/News_Category_Dataset_v3.json.dvc`):** `bcd4791916daeac3fa5dc76786dd8bd5`
- **Git Commit SHA:** `1dec4e0bf46948eb92ab69eb1e79f9cb607bbaca`
- **Champion Run ID:** `3a8bb6ad278e48f8947ef7edf0ffa4d8`
- **Референсна метрика (`test_macro_f1`):** `0.3493` (`val_macro_f1`: `0.3971`)

### Відтворення запуску за ідентифікаторами походження

Допустима похибка відтворення метрики (`tolerance`): **`±0.005`** за `test_macro_f1`.

**Варіант 1 — на чистому клоні репозиторію (без попередньо існуючого `run_id` у локальному MLflow):**
Скрипт звіряє `dvc_data_hash` та `.dvc`-файл із `git_commit_sha`, підтягує дані через DVC (`minio` або публічний `dagshub`), повторно навчає модель, логує новий запуск у MLflow та перевіряє збіг `test_macro_f1` у межах `±0.005`:

```bash
uv run python scripts/reproduce_run.py \
  --data-hash bcd4791916daeac3fa5dc76786dd8bd5 \
  --git-commit 1dec4e0bf46948eb92ab69eb1e79f9cb607bbaca \
  --c-reg 2.0 \
  --max-features 25000 \
  --expected-macro-f1 0.3493 \
  --tolerance 0.005
```

**Варіант 2 — за Run ID із вашого локального MLflow Server** (після виконання `uv run python scripts/train_mlflow.py` підставте виведений `Champion Run ID`; у референсному прогоні це `3a8bb6ad278e48f8947ef7edf0ffa4d8`):

```bash
uv run python scripts/reproduce_run.py --run-id <CHAMPION_RUN_ID> --tolerance 0.005
```

## LLM Baseline та трекінг промптів (Lab 3)

Для прямого порівняння з класичними моделями Lab 2 реалізовано zero-shot класифікатор новин через уніфікований OpenAI-сумісний клієнт ([`src/news_classifier/llm.py`](src/news_classifier/llm.py)). Параметри підключення (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, `LLM_REASONING_EFFORT`) задаються через змінні середовища у `.env`, що дозволяє запускати експерименти локально через Ollama без витрат на API та за потреби перемикатися на зовнішній провайдер без зміни коду.

Шаблон промпту зберігається як окремий версіонований файл [`prompts/baseline_classify.txt`](prompts/baseline_classify.txt): під час кожного запуску обчислюється його SHA-256 хеш, а сам файл логується як артефакт у той самий експеримент MLflow (`news-category-classification`), що й моделі Lab 2.

### Запуск LLM-бейзлайну

Переконайтеся, що запущені локальний стек (`docker compose up -d`) та Ollama із завантаженою моделлю (`ollama pull gemma4:12b`):

```bash
uv run python scripts/run_llm_baseline.py --sample-size 150
```

### Порівняння метрик (Lab 2 vs. LLM Baseline)

Оцінювання LLM проведено на детермінованій стратифікованій підвибірці зі зрізу `Test (2016)` (`150` статей, `30` унікальних рубрик, `seed=42`); список допустимих категорій сформовано виключно з `Train (2012–2014)` без витоку даних.

| Модель | Вибірка | Macro-F1 (основна) | Weighted-F1 | Accuracy | Invalid Labels |
| --- | --- | ---: | ---: | ---: | ---: |
| Rule-based Baseline (Lab 2) | Test (2016, 32 098) | 0.0853 | 0.2846 | 0.2570 | — |
| ML Baseline: TF-IDF + Feast + LogReg (Lab 2 `@champion`) | Test (2016, 32 098) | **0.3493** | **0.5735** | 0.5533 | — |
| LLM Zero-shot: `gemma4:12b` (Lab 3) | Test (2016, 150 strat.) | 0.3028 | 0.5601 | **0.5733** | 0.00% |

### Референсний запуск, токени та затримки

- **MLflow Run ID:** `a7d7102a25854b63bb4fd40f42a44df8` (`llm-baseline-gemma4-12b-26287921`)
- **Модель та параметри:** `gemma4:12b` (локальна Ollama, NVIDIA RTX 5060 Ti 16GB), `temperature=0.0`, `max_tokens=16`, `reasoning_effort=none`
- **Промпт:** `prompts/baseline_classify.txt` (`SHA-256: 26287921a77505fd1fd4f16615482ada1e9a0e8d12e86f0f4192df98309e5a93`)
- **Токени (in / out):** `36 917` / `535` за 150 запитів (у середньому `246.1` in / `3.6` out на запит)
- **Затримка (150 викликів, із холодним першим префіксом):** `cold = 199.31 мс`, `p50 = 186.24 мс`, `p95 = 204.98 мс` (сумарний час обчислень `28.418 с`)
- **Пряма вартість інференсу:** `$0.00` (локальна GPU)

## Відтворюваний RAG-конвеєр (`pgvector` + `sentence-transformers`)

Для побудови векторного пошуку по історичних статтях HuffPost без витоку даних із тестової вибірки реалізовано двохетапний RAG-конвеєр ([`src/news_classifier/rag.py`](src/news_classifier/rag.py)) поверх розширення **`pgvector`** у PostgreSQL.

Усі параметри індексації та пошуку винесено в єдиний конфігураційний файл [`configs/rag.yaml`](configs/rag.yaml) (`SHA-256: 338345fba738...`), з якого читають і скрипт завантаження, і шлях запиту:
- **Корпус без витоку даних:** детермінована стратифікована вибірка з історичного зрізу `Train (2012–2014)` (`seed=42`);
- **Чанкінг:** `chunk_size = 400` символів, `chunk_overlap = 50` символів;
- **Модель ембедингів:** локальна `sentence-transformers/all-MiniLM-L6-v2` (розмірність `384`, обчислення на CPU, L2-нормалізація);
- **Векторне сховище:** таблиця `news_rag_chunks` у базі `news_warehouse` з індексом `HNSW` (`vector_cosine_ops`);
- **Пошук:** `top_k = 5` найближчих фрагментів за косинусною подібністю.

### Індексація корпусу (`make ingest`)

Переконайтеся, що контейнер PostgreSQL запущений (`docker compose up -d postgres`), та виконайте команду ідемпотентної індексації:

```bash
make ingest
```

Команда перезбирає таблицю `news_rag_chunks` і виводить фактичну кількість проіндексованих записів:

| Показник | Значення |
| --- | ---: |
| Цільова таблиця в PostgreSQL (`news_warehouse`) | `news_rag_chunks` |
| Проіндексовано документів (`Indexed documents`) | **15 000** |
| Проіндексовано векторних чанків (`Indexed chunks`) | **15 107** |

### Шлях запиту (Query Path) та другий версіонований промпт

Під час запиту текст статті кодується моделлю `all-MiniLM-L6-v2`, у `pgvector` виконується пошук `top-k` найближчих історичних фрагментів, після чого знайдені приклади підставляються у другий окремий версіонований файл промпту [`prompts/rag_classify.txt`](prompts/rag_classify.txt) (`SHA-256: f478f10c7767...`) і передаються в `gemma4:12b`:

```bash
uv run python scripts/query_rag.py
```

На контрольному запиті (*«New Study Links Morning Meditation to Lower Cortisol Levels...»*) пошук повернув 5 релевантних історичних фрагментів про медитацію та стрес (косинусна подібність `0.6042`–`0.5149`), а LLM визначила категорію **`WELLNESS`** (`valid=True`, `614` вхідних і `3` вихідних токени).

## Оцінка пошуку (Retrieval), якості відповідей та ресурсів (Lab 3)

Для об'єктивної оцінки семантичного пошуку та генерації відповідей сформовано оцінювальний набір [`data/eval/rag_eval_set.json`](data/eval/rag_eval_set.json) із **25 перефразованих запитань** за 25 різними рубриками проіндексованого корпусу (`news_rag_chunks`, `seed=42`). Запитання згенеровано за допомогою `gemma4:12b` та перевірено вручну, щоб прибрати прямі заголовки, власні назви й унікальні фрази зі статей — це виключає тривіальний збіг за ключовими словами.

### Метрики та конфігурація оцінювання

- **Метрики пошуку (Retrieval):** `Hit Rate@k` та `MRR@k` (Mean Reciprocal Rank), обчислені за точним ідентифікатором релевантного документа (`relevant_doc_id`).
- **Метрика відповідей (Answer Metric):** `LLM-as-a-judge` (`gemma4:12b`, шкала `0 / 1 / 2`, нормована до `[0, 1]`) із версіонованим файлом промпту [`prompts/llm_judge.txt`](prompts/llm_judge.txt).
- **Промпт генерації відповідей:** [`prompts/rag_qa.txt`](prompts/rag_qa.txt) (`temperature=0.0`, `max_tokens=128`).
- **Запуск серії експериментів у MLflow:**

```bash
uv run python scripts/eval_rag.py
```

### Порівняння результатів при зміні параметра `top_k`

У межах експерименту варіювалася кількість знайдених фрагментів `top_k ∈ {1, 3, 5, 10}` при фіксованих `chunk_size=400`, `chunk_overlap=50` та моделі ембедингів `sentence-transformers/all-MiniLM-L6-v2` (усі 4 запуски залоговані в MLflow експеримент `news-category-classification`):

| `top_k` | Hit Rate@k | MRR@k | Answer Score (0..1) | Avg Tokens (in / out) | Latency p50 (мс) | Latency p95 (мс) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.2000 | 0.2000 | 0.2000 | 213.8 / 11.6 | 237.53 | 428.02 |
| 3 | 0.5600 | 0.3533 | 0.3800 | 361.1 / 18.5 | 440.15 | 560.93 |
| 5 | 0.6000 | 0.3613 | 0.3800 | 506.6 / 20.7 | 495.08 | 628.76 |
| 10 | **0.6800** | **0.3720** | **0.4800** | 873.9 / 25.3 | 692.24 | 878.81 |

**Висновки з експерименту:**
- Збільшення `top_k` з `1` до `10` підвищує `Hit Rate@k` більш ніж утричі (з `0.2000` до `0.6800`), а `Answer Score` — з `0.2000` до `0.4800`, оскільки додаткові релевантні фрагменти дають моделі достатній фактичний контекст без вигадок.
- Середня кількість вхідних токенів зростає пропорційно до `top_k` (від `213.8` до `873.9` токенів на запит), проте затримка локального інференсу на NVIDIA RTX 5060 Ti 16GB навіть для `top_k = 10` (`p50 = 692.24 мс`, `p95 = 878.81 мс`) впевнено вкладається у бюджет `≤ 3 000 мс` за нульових прямих витрат на API (`$0.00`).
