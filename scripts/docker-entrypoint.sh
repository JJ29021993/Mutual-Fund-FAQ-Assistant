#!/bin/sh
# Railway/Docker entrypoint: ensure Chroma exists, then serve FastAPI on $PORT.
set -eu

CHROMA_DIR="${CHROMA_PERSIST_DIR:-/app/data/chroma_db}"
PORT="${PORT:-8000}"
HOST="${API_HOST:-0.0.0.0}"

# Fresh volume or missing image index → rebuild from committed chunks.jsonl.
if [ ! -d "$CHROMA_DIR" ] || [ -z "$(ls -A "$CHROMA_DIR" 2>/dev/null || true)" ]; then
  echo "chroma_db missing or empty at $CHROMA_DIR — building from chunks.jsonl"
  python scripts/build_index.py --from-chunks
fi

# If an operator mounts a volume over CHROMA_PERSIST_DIR but ships newer
# processed JSON in the image, force a rebuild with REBUILD_INDEX_ON_START=1.
if [ "${REBUILD_INDEX_ON_START:-0}" = "1" ]; then
  echo "REBUILD_INDEX_ON_START=1 — rebuilding Chroma from chunks.jsonl"
  python scripts/build_index.py --from-chunks
fi

exec uvicorn backend.app.main:app --host "$HOST" --port "$PORT"
