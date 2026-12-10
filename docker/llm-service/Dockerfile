FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    APP_ROOT=/app \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.5.0"

RUN pip install --no-cache-dir \
    "fastapi>=0.115.0" \
    "uvicorn>=0.32.0" \
    "prometheus-client>=0.21.0" \
    "openai>=1.50.0" \
    "sentence-transformers>=3.0.0" \
    "sqlalchemy>=2.0.0" \
    "psycopg2-binary>=2.9.13" \
    "pyyaml>=6.0.4" \
    "pandas>=2.2.0" \
    "numpy>=1.26.0"

# Попереднє кешування лише легкої моделі ембедингів (~90 МБ); сама LLM залишається поза кластером
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')"

COPY src/ /app/src/
COPY configs/rag.yaml /app/configs/rag.yaml
COPY prompts/ /app/prompts/

EXPOSE 8001

CMD ["uvicorn", "news_classifier.serving.llm_app:app", "--host", "0.0.0.0", "--port", "8001"]
