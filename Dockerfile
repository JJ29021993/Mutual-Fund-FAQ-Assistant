# Mutual Fund FAQ Assistant — Railway backend image
# Builds Chroma from committed data/processed/chunks.jsonl (data/raw is not required).

FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

COPY backend /app/backend
COPY scripts /app/scripts
COPY data/manifest /app/data/manifest
COPY data/processed /app/data/processed
COPY pyproject.toml /app/pyproject.toml

ENV EMBEDDING_DEVICE=cpu \
    HF_HOME=/app/.hf_cache \
    TRANSFORMERS_CACHE=/app/.hf_cache \
    HUGGINGFACE_HUB_CACHE=/app/.hf_cache \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Rebuild Chroma (+ refresh BM25) from committed chunks — no data/raw needed.
# Do not run verify_corpus.py here: it requires data/raw/snapshot_metadata.json,
# which is gitignored / dockerignored and absent at image build time.
RUN python scripts/build_index.py --from-chunks

COPY scripts/docker-entrypoint.sh /app/scripts/docker-entrypoint.sh
RUN chmod +x /app/scripts/docker-entrypoint.sh

ENV API_HOST=0.0.0.0 \
    LOG_LEVEL=INFO \
    CHROMA_PERSIST_DIR=/app/data/chroma_db \
    SQLITE_DB_PATH=/app/data/threads.sqlite3

EXPOSE 8000

# Use sh explicitly so CRLF checkouts still start cleanly on Railway.
ENTRYPOINT ["sh", "/app/scripts/docker-entrypoint.sh"]
