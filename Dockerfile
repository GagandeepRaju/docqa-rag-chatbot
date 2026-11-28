# One image for production: the API also serves the built frontend.

# --- Stage 1: build the React frontend ---------------------------------------
FROM node:22-alpine AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# --- Stage 2: API plus static frontend ---------------------------------------
FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    EMBEDDING_CACHE_DIR=/app/models \
    QDRANT_PATH=/app/data/qdrant \
    STATIC_DIR=/app/static
WORKDIR /app

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the embedding model at build time so the container starts fast and
# needs no network access to answer its first request.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/app/models')"

COPY backend/app ./app
COPY backend/sample/sample-handbook.pdf ./sample/sample-handbook.pdf
COPY --from=frontend /frontend/dist ./static

RUN useradd --create-home appuser \
    && mkdir -p /app/data \
    && chown -R appuser /app/data /app/models
USER appuser

EXPOSE 8000
# Hosts such as Render provide the port to listen on in $PORT.
CMD ["sh", "-c", "uvicorn app.server:app --host 0.0.0.0 --port ${PORT:-8000}"]
