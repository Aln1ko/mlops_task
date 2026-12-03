# Офіційний образ Apache Airflow 3 (всередині вже Python 3.12)
FROM apache/airflow:3.0.2

# Довстановлюємо пакети, які потрібні нашим ETL-задачам:
# - pandas, pyarrow: робота з JSONL і Parquet
# - psycopg2-binary, sqlalchemy: підключення до нашого PostgreSQL (news_warehouse)
RUN pip install --no-cache-dir \
    pandas \
    pyarrow \
    psycopg2-binary \
    sqlalchemy
