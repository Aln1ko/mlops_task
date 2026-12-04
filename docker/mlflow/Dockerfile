FROM python:3.12-slim

RUN pip install --no-cache-dir \
    "mlflow>=2.16,<3.0" \
    "sqlalchemy>=2.0,<2.1" \
    "psycopg2-binary>=2.9" \
    "boto3>=1.34"

EXPOSE 5000
