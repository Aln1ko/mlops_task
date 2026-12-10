FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN pip install --no-cache-dir \
    "evidently>=0.4.30,<0.7.0" \
    "pandas>=2.2.0,<3.0" \
    "numpy>=1.26.0,<2.3" \
    "scikit-learn>=1.5.0" \
    "sqlalchemy>=2.0.0" \
    "psycopg2-binary>=2.9.13" \
    "prometheus-client>=0.21.0"

COPY src/news_classifier/monitoring/ /app/src/news_classifier/monitoring/
COPY configs/reference_window.csv /app/configs/reference_window.csv

CMD ["python", "-m", "news_classifier.monitoring.drift_job"]
