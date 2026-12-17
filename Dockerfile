FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AGRIGRADE_DB_PATH=/app/data/agrigrade_history.db \
    AGRIGRADE_CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-backend.txt ./
RUN pip install --no-cache-dir -r requirements-backend.txt

COPY ml_pipeline/__init__.py ml_pipeline/config.py ml_pipeline/preprocessing.py ./ml_pipeline/
COPY ml_pipeline/artifacts/agrigrade_mobilenetv3.onnx ml_pipeline/artifacts/model_metadata.json ./ml_pipeline/artifacts/
COPY backend ./backend

RUN mkdir -p /app/data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
