FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_BACKEND=transformer \
    MODEL_DIR=/app/models/mbert \
    LOG_DIR=/app/logs \
    OMP_NUM_THREADS=4

WORKDIR /app

RUN pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY infra/requirements/api.txt requirements.txt
RUN pip install -r requirements.txt

COPY src/backend/app/ src/backend/app/
COPY src/backend/configs/ src/backend/configs/
COPY src/backend/migrations/ src/backend/migrations/
COPY src/backend/alembic.ini src/backend/alembic.ini
COPY data/processed/label_mapping.json data/processed/label_mapping.json

RUN useradd --create-home appuser && mkdir -p /app/logs && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

WORKDIR /app/src/backend
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
