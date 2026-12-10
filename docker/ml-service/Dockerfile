FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN pip install --no-cache-dir \
    "fastapi>=0.115.0" \
    "uvicorn>=0.32.0" \
    "prometheus-client>=0.21.0" \
    "mlflow>=2.16,<3.0" \
    "scikit-learn>=1.9.1" \
    "pandas>=2.2.0" \
    "numpy>=1.26.0" \
    "sqlalchemy>=2.0.0" \
    "psycopg2-binary>=2.9.13" \
    "boto3>=1.34.0" \
    "pyyaml>=6.0.4"

COPY src/ /app/src/

EXPOSE 8000

CMD ["uvicorn", "news_classifier.serving.ml_app:app", "--host", "0.0.0.0", "--port", "8000"]
