# Blackjack Radar: backend (FastAPI) + built dashboard in one image.
# Base images can be overridden, e.g. when Docker Hub rate-limits:
#   docker build --build-arg NODE_IMAGE=mirror.gcr.io/library/node:22-slim \
#                --build-arg PYTHON_IMAGE=mirror.gcr.io/library/python:3.12-slim .
ARG NODE_IMAGE=node:22-slim
ARG PYTHON_IMAGE=python:3.12-slim

# ---- 1. build the dashboard -------------------------------------------------
FROM ${NODE_IMAGE} AS web
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- 2. backend + built dashboard -------------------------------------------
FROM ${PYTHON_IMAGE} AS app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    BJR_DATA_DIR=/data \
    BJR_FRONTEND_DIST=/app/frontend/dist \
    NUMBA_CACHE_DIR=/data/numba-cache
# tesseract: optional OCR of banners/limits; libglib: OpenCV runtime; curl: healthcheck
RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr libglib2.0-0 curl \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app/backend
COPY backend/pyproject.toml ./
COPY backend/bjradar ./bjradar
RUN pip install --no-cache-dir ".[fast,postgres,ocr]"
COPY --from=web /app/frontend/dist /app/frontend/dist
RUN useradd --create-home --uid 1000 bjr && mkdir -p /data && chown -R bjr /data
USER bjr
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1
CMD ["bjradar", "serve", "--host", "0.0.0.0", "--port", "8000"]
