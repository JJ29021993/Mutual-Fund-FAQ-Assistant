"""Shared BAAI/bge-small-en-v1.5 embedding wrapper for indexing and retrieval.

Documents are encoded without a prefix. Queries use the BGE v1.5 retrieval
instruction prefix. All vectors are L2-normalized (cosine-ready).
"""

from __future__ import annotations

import threading
from functools import lru_cache
from typing import List, Optional, Sequence

from backend.app.config import (
    BGE_QUERY_INSTRUCTION_PREFIX,
    EMBEDDING_DIMENSION,
    EMBEDDING_MAX_SEQ_LENGTH,
    Settings,
    get_settings,
)


class EmbeddingService:
    """Local sentence-transformers encoder for BAAI/bge-small-en-v1.5."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.model_name = self.settings.embedding_model
        self.device = self.settings.embedding_device
        self.normalize = self.settings.embedding_normalize
        self._model = None
        # sentence-transformers / torch encode is not reliably re-entrant across
        # concurrent FastAPI tasks; serialize encode calls process-wide.
        self._encode_lock = threading.Lock()

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
            # Cap at the model max so long embed_text never silently truncates past 512.
            self._model.max_seq_length = EMBEDDING_MAX_SEQ_LENGTH
        return self._model

    @property
    def dimension(self) -> int:
        return EMBEDDING_DIMENSION

    def token_length(self, text: str) -> int:
        """Return the number of tokens the BGE tokenizer would assign to ``text``."""
        with self._encode_lock:
            model = self._load_model()
            return len(model.tokenizer.encode(text, add_special_tokens=True))

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        """Encode chunk ``embed_text`` values (no instruction prefix)."""
        if not texts:
            return []
        with self._encode_lock:
            model = self._load_model()
            vectors = model.encode(
                list(texts),
                normalize_embeddings=self.normalize,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> List[float]:
        """Encode a search query with the BGE v1.5 retrieval instruction prefix."""
        prefixed = f"{BGE_QUERY_INSTRUCTION_PREFIX}{query.strip()}"
        with self._encode_lock:
            model = self._load_model()
            vector = model.encode(
                prefixed,
                normalize_embeddings=self.normalize,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        return vector.tolist()


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """Return a process-wide cached embedding service."""
    return EmbeddingService()
