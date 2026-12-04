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
| --- | --- | --- | --- |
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

### Запуск локальної інфраструктури (PostgreSQL + MinIO)

```bash
cp .env.example .env
docker compose up -d
```

Після запуску піднімаються PostgreSQL 16 із `pgvector` (`localhost:5432`, бази `news_warehouse`, `airflow`, `mlflow`), S3 API (`http://localhost:9000`) та веб-консоль сховища (`http://localhost:9001`) із попередньо створеними бакетами `dvc-storage` і `mlflow-artifacts`.

## Оркестрований ETL-пайплайн (Apache Airflow 3)

### Архітектура DAG та робота з інтервалами в Airflow 3

Пайплайн реалізовано у [`dags/news_etl_dag.py`](dags/news_etl_dag.py) (бізнес-логіка — у [`src/news_classifier/etl.py`](src/news_classifier/etl.py)) як послідовний граф із 5 задач:

1. **`extract`** (`extract_batch`) — зчитує сирий JSON Lines датасет, фільтрує статті за напіввідкритим інтервалом `[data_interval_start, data_interval_end)` та зберігає проміжний зріз у Parquet (`data/processed/staging/`).
2. **`validate`** (`validate_batch`) — виконує pre-load перевірку якості сирого батчу (відповідність схеми колонок, непорожній зріз, валідність і межі дат, `0%` порожніх значень у `category` та `≤ 5%` у `headline`).
3. **`transform`** (`transform_batch`) — видаляє поле `link` (захист від data leakage), нормалізує тексти та категорії (`UPPER`), виділяє `author_id` і додає службові поля `batch_month` та `loaded_at`.
4. **`load`** (`load_batch`) — ідемпотентно завантажує очищений батч у таблицю `cleaned_news` бази PostgreSQL (`news_warehouse`).
5. **`quality_check`** (`quality_check_batch`) — виконує post-load перевірку інваріантів безпосередньо в таблиці `cleaned_news` (відсутність колонки `link`, точний збіг кількості вставлених рядків за інтервал, відсутність порожніх `headline`/`category` та верхній регістр категорій).

**Вибір механізму інтервалів у Airflow 3:**
У Airflow 3 стандартні cron-рядки на кшталт `@monthly` більше не формують вікно даних (`data_interval_start == data_interval_end`). Для коректної пакетної обробки історичних місячних зрізів у DAG явно використано **`CronDataIntervalTimetable("@monthly", timezone="UTC")`** із модуля `airflow.timetables.interval` (із додатковою підстраховкою `_resolve_interval` на випадок ручного запуску без інтервалу).

### Запуск пайплайну для конкретного часового інтервалу

Щоб виконати ETL для одного календарного місяця (наприклад, січень 2012: `[2012-01-01, 2012-02-01)`), після підняття контейнерів (`docker compose up -d`) та зняття `news_etl_dag` із паузи в UI (`http://localhost:8080`) виконайте:

```bash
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

Для перевірки інтервал за січень 2012 (`2012-01-01` – `2012-02-01`) було запущено двічі (первинний запуск та повторний перезапуск через **Clear Run** в UI Airflow):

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

Опис сутності (`Entity("author")`) та представлення ознак (`FeatureView("author_stats")`) міститься у [`feature_repo/features.py`](feature_repo/features.py).

### Ініціалізація та перевірка відсутності зазирання в майбутнє

```bash
uv run feast -c feature_repo apply
uv run python scripts/demo_feast_pit.py
```

Приклад виводу (мітка часу запиту потрапляє між зрізами `2012-02-01` та `2012-03-01`, тому Feast повертає значення попереднього зрізу):

| author_id | event_timestamp | author_articles_30d | author_avg_headline_len_30d | author_top_category_90d | feature_version |
| --- | --- | ---: | ---: | --- | --- |
| `aaron anson` | `2012-02-15 12:00:00+00:00` | 1 | 21.0 | `WELLNESS` | `v1` |


**Аналіз результатів:** навчена ML-модель (`TF-IDF + Feast + LogisticRegression`) випереджає евристичний бейзлайн на правилах більш ніж у 4 рази за цільовою метрикою `Macro-F1` на обох позачасових зрізах (`0.3971` проти `0.0819` на Validation та `0.3493` проти `0.0853` на Test). Помітний розрив між якістю на `Train` (`0.8653`) та `Validation`/`Test` (`0.3971`/`0.3493`) зумовлений поєднанням перенавчання високорозмірної лінійної моделі (25 000 TF-IDF ознак при `C=2.0`) та природного часового зсуву розподілу рубрик (Label/Concept Drift) у HuffPost між лайфстайл-періодом 2012–2014 років і політичним циклом 2015–2016 років.

=== Таблиця результатів ===
| Модель | Вибірка | Macro-F1 (основна) | Weighted-F1 | Accuracy |
| --- | --- | ---: | ---: | ---: |
| Rule-based Baseline (Keywords) | Train (2012-2014) | 0.1392 | 0.2738 | 0.3200 |
| ML Baseline (TF-IDF + Feast + LogReg) | Train (2012-2014) | **0.8653** | 0.8645 | 0.8631 |
| Rule-based Baseline (Keywords) | Validation (2015) | 0.0819 | 0.1813 | 0.1432 |
| ML Baseline (TF-IDF + Feast + LogReg) | Validation (2015) | **0.3971** | 0.6020 | 0.5791 |
| Rule-based Baseline (Keywords) | Test (2016) | 0.0853 | 0.2846 | 0.2570 |
| ML Baseline (TF-IDF + Feast + LogReg) | Test (2016) | **0.3493** | 0.5735 | 0.5533 |


## Трекінг експериментів (MLflow), Model Registry та відтворюваність

Сервер трекінгу **MLflow** (`http://localhost:5000`) із **PostgreSQL** (`mlflow`) як backend store та **MinIO** (`http://localhost:9000`, консоль `http://localhost:9001`, бакет `mlflow-artifacts`) як S3-сховищем артефактів піднімається через Docker Compose:

```bash
docker compose up -d --build
```

### Запуск експериментів та реєстрація `@champion`

```bash
uv run python scripts/train_mlflow.py
```

Кожен запуск логує гіперпараметри (`c_reg`, `max_features`, `ngram_range`, `feature_version`), метрики (`train_*`, `val_*`, `test_*`), серіалізований `sklearn` Pipeline та ідентифікатори походження (**lineage**):
- **Модель у Model Registry:** `news-category-classifier` (версія `1`, аліас **`champion`**)
- **DVC Data Hash (`data/raw/News_Category_Dataset_v3.json.dvc`):** `bcd4791916daeac3fa5dc76786dd8bd5`
- **Git Commit SHA:** `1dec4e0bf46948eb92ab69eb1e79f9cb607bbaca`
- **Champion Run ID:** `3a8bb6ad278e48f8947ef7edf0ffa4d8`
- **Референсна метрика (`test_macro_f1`):** `0.3493` (`val_macro_f1`: `0.3971`)

### Відтворення запуску за ідентифікаторами походження

Допустима похибка відтворення метрики (`tolerance`): **`±0.005`** за `test_macro_f1`.

Відтворення за Run ID (скрипт зчитує `dvc_data_hash`, `git_commit_sha` та параметри з MLflow, звіряє дані через DVC і логує контрольний запуск):

```bash
uv run python scripts/reproduce_run.py --run-id 3a8bb6ad278e48f8947ef7edf0ffa4d8 --tolerance 0.005
```

Або напряму за хешем даних та хешем коміту:

```bash
uv run python scripts/reproduce_run.py \
  --data-hash bcd4791916daeac3fa5dc76786dd8bd5 \
  --git-commit 1dec4e0bf46948eb92ab69eb1e79f9cb607bbaca \
  --c-reg 2.0 \
  --max-features 25000 \
  --expected-macro-f1 0.3493 \
  --tolerance 0.005
```
