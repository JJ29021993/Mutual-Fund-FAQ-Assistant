"""Hybrid retrieval, scheme resolution, and grounded generation."""

from backend.app.rag.embeddings import EmbeddingService, get_embedding_service
from backend.app.rag.generator import (
    GENERATOR_MAX_TOKENS,
    GENERATOR_TEMPERATURE,
    GenerationResult,
    GroundedGenerator,
    build_user_prompt,
    format_context_snippets,
    generate_grounded_answer,
    get_grounded_generator,
    select_context_chunks,
    should_echo_fact_card,
)
from backend.app.rag.hybrid_retriever import (
    HybridRetriever,
    RetrievalResult,
    RetrievedChunk,
    detect_fact_categories,
    get_hybrid_retriever,
    rrf_fuse,
)
from backend.app.rag.scheme_resolver import (
    SchemeMatch,
    SchemeResolution,
    build_clarification,
    find_scheme_matches,
    looks_like_coreference,
    resolve_scheme,
    rewrite_query_with_scheme,
)

__all__ = [
    "EmbeddingService",
    "GENERATOR_MAX_TOKENS",
    "GENERATOR_TEMPERATURE",
    "GenerationResult",
    "GroundedGenerator",
    "HybridRetriever",
    "RetrievalResult",
    "RetrievedChunk",
    "SchemeMatch",
    "SchemeResolution",
    "build_clarification",
    "build_user_prompt",
    "detect_fact_categories",
    "find_scheme_matches",
    "format_context_snippets",
    "generate_grounded_answer",
    "get_embedding_service",
    "get_grounded_generator",
    "get_hybrid_retriever",
    "looks_like_coreference",
    "resolve_scheme",
    "rewrite_query_with_scheme",
    "rrf_fuse",
    "select_context_chunks",
    "should_echo_fact_card",
]
