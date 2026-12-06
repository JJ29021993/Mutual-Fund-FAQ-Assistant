"""ChromaDB + BM25 index builders for the hybrid corpus."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from backend.app.config import EMBEDDING_DIMENSION, Settings, get_settings
from backend.app.rag.chunk_models import CorpusChunk
from backend.app.rag.embeddings import EmbeddingService, get_embedding_service

logger = logging.getLogger("indexing")

BM25_CORPUS_FILENAME = "bm25_corpus.json"


def load_chunks_jsonl(path: Path) -> List[CorpusChunk]:
    chunks: List[CorpusChunk] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                chunks.append(CorpusChunk.model_validate_json(line))
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"Invalid chunk on line {line_no} of {path}: {exc}") from exc
    return chunks


def tokenize_for_bm25(text: str) -> List[str]:
    # Keep decimal TERs (0.79%), currency (₹100), and alphanumerics for lexical recall.
    return re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)?%?|₹[0-9]+(?:\.[0-9]+)?|[₹%]", text.lower())


def build_bm25_corpus(
    chunks: Sequence[CorpusChunk],
    output_path: Path,
) -> Path:
    """Serialize tokenized ``embed_text`` artifacts for rank-bm25."""
    payload = {
        "chunk_ids": [c.chunk_id for c in chunks],
        "tokenized_corpus": [tokenize_for_bm25(c.embed_text) for c in chunks],
        "embedding_model": get_settings().embedding_model,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    logger.info("Wrote BM25 corpus (%d docs) -> %s", len(chunks), output_path)
    return output_path


def _collection_metadata(settings: Settings) -> Dict[str, Any]:
    return {
        "hnsw:space": settings.chroma_distance_metric,
        "embedding_model": settings.embedding_model,
        "embedding_dimension": EMBEDDING_DIMENSION,
    }


def assert_collection_compatible(collection, settings: Optional[Settings] = None) -> None:
    """Raise if an existing Chroma collection was built with a different embedding contract."""
    settings = settings or get_settings()
    meta = dict(getattr(collection, "metadata", None) or {})
    expected = _collection_metadata(settings)
    mismatches = []
    for key, expected_value in expected.items():
        actual = meta.get(key)
        # Chroma may store ints as strings depending on version.
        if actual is None:
            mismatches.append(f"{key}=missing (expected {expected_value!r})")
            continue
        if str(actual) != str(expected_value):
            mismatches.append(f"{key}={actual!r} (expected {expected_value!r})")
    if mismatches:
        raise RuntimeError(
            "Chroma collection metadata does not match BAAI/bge-small-en-v1.5 contract: "
            + "; ".join(mismatches)
        )


def get_or_create_collection(
    settings: Optional[Settings] = None,
    *,
    reset: bool = False,
):
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    settings = settings or get_settings()
    persist_dir = Path(settings.chroma_persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    name = settings.chroma_collection_name
    if reset:
        try:
            client.delete_collection(name)
            logger.info("Deleted existing Chroma collection %s", name)
        except Exception:  # noqa: BLE001
            pass

    collection = client.get_or_create_collection(
        name=name,
        metadata=_collection_metadata(settings),
    )
    assert_collection_compatible(collection, settings)
    return client, collection


def upsert_chunks_to_chroma(
    chunks: Sequence[CorpusChunk],
    *,
    embeddings: Optional[EmbeddingService] = None,
    settings: Optional[Settings] = None,
    reset: bool = False,
    batch_size: int = 64,
) -> int:
    """Embed ``embed_text`` with BGE and upsert into ChromaDB with cosine metadata."""
    settings = settings or get_settings()
    embeddings = embeddings or get_embedding_service()
    _, collection = get_or_create_collection(settings, reset=reset)

    total = 0
    for start in range(0, len(chunks), batch_size):
        batch = list(chunks[start : start + batch_size])
        vectors = embeddings.embed_documents([c.embed_text for c in batch])
        if any(len(v) != EMBEDDING_DIMENSION for v in vectors):
            raise RuntimeError(
                f"Expected {EMBEDDING_DIMENSION}-dim embeddings from {settings.embedding_model}"
            )
        collection.upsert(
            ids=[c.chunk_id for c in batch],
            documents=[c.text for c in batch],
            embeddings=vectors,
            metadatas=[c.chroma_metadata() for c in batch],
        )
        total += len(batch)
        logger.info("Upserted %d / %d chunks into ChromaDB", total, len(chunks))
    return total


def build_indexes_from_chunks(
    chunks: Sequence[CorpusChunk],
    *,
    settings: Optional[Settings] = None,
    bm25_path: Optional[Path] = None,
    reset_chroma: bool = True,
) -> Dict[str, Any]:
    settings = settings or get_settings()
    bm25_path = bm25_path or (Path(settings.processed_chunks_path).parent / BM25_CORPUS_FILENAME)
    build_bm25_corpus(chunks, bm25_path)
    upserted = upsert_chunks_to_chroma(chunks, settings=settings, reset=reset_chroma)
    return {
        "chunk_count": len(chunks),
        "chroma_upserted": upserted,
        "bm25_path": str(bm25_path),
        "chroma_persist_dir": str(settings.chroma_persist_dir),
        "collection": settings.chroma_collection_name,
        "embedding_model": settings.embedding_model,
    }
