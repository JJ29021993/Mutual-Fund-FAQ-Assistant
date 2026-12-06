"""Hybrid retriever: Chroma dense + BM25 lexical + RRF + single-source consolidate.

On load, asserts the Chroma collection embedding contract matches runtime settings
(``BAAI/bge-small-en-v1.5``, 384-dim, cosine). When a ``scheme_slug`` is resolved,
both channels hard-filter to that slug **or** ``scheme_slug="*"`` (procedural /
regulatory). Rankings are fused with Reciprocal Rank Fusion, boosted when
``fact_category`` matches query keywords (scheme + procedural), with overview
profile injection and a dense-channel disagreement guard, then collapsed to one
``source_url`` via **max** member score (not sum).
"""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from backend.app.config import EMBEDDING_DIMENSION, Settings, get_settings
from backend.app.rag.chunk_models import CorpusChunk
from backend.app.rag.embeddings import EmbeddingService, get_embedding_service
from backend.app.rag.indexing import (
    BM25_CORPUS_FILENAME,
    assert_collection_compatible,
    get_or_create_collection,
    load_chunks_jsonl,
    tokenize_for_bm25,
)

logger = logging.getLogger("hybrid_retriever")

DENSE_TOP_K: int = 6
BM25_TOP_K: int = 6
MAX_CONTEXT_CHUNKS: int = 3
RRF_K: int = 60
FACT_CATEGORY_BOOST: float = 0.05
SCHEME_PROFILE_PENALTY: float = 0.015
SCHEME_PROFILE_INJECT_SCORE: float = 0.02
DENSE_DISAGREEMENT_BOOST: float = 0.04
# Minimum fused score for the winning source group (RRF ~1/(60+rank)).
MIN_SOURCE_SCORE: float = 0.012

_AUTHORITY_RANK: Dict[str, int] = {
    "amc": 0,
    "amfi": 1,
    "sebi": 2,
    "mfcentral": 3,
    "groww": 4,
}

# Longer / more specific patterns first. Procedural patterns precede generic scheme ones
# that might otherwise steal the match (e.g. "lock-in" vs ELSS wording).
_FACT_CATEGORY_PATTERNS: Sequence[Tuple[re.Pattern[str], str]] = (
    # --- Procedural / regulatory ---
    (
        re.compile(
            r"\bcapital\s+gains?(?:\s+(?:report|statement|tax))?\b",
            re.IGNORECASE,
        ),
        "capital_gains_report",
    ),
    (
        re.compile(
            r"\bcas\b|\bconsolidated\s+account\s+statement\b",
            re.IGNORECASE,
        ),
        "cas_statement",
    ),
    (
        re.compile(
            r"\b(?:account|holding)\s+statements?\b|\bdownload\s+(?:my\s+)?(?:mf\s+)?statement\b",
            re.IGNORECASE,
        ),
        "account_statement",
    ),
    (
        re.compile(r"\bhow\s+to\s+redeem\b|\bredeem(?:ing)?\s+(?:mutual\s+fund\s+)?units?\b", re.IGNORECASE),
        "how_to_redeem",
    ),
    (
        re.compile(r"\bhow\s+to\s+invest\b|\binvest\s+in\s+(?:a\s+)?mutual\s+fund\b", re.IGNORECASE),
        "how_to_invest",
    ),
    (
        re.compile(
            r"\belss\b.*\block[\s-]?in|\block[\s-]?in\b.*\belss\b|\bstatutory\s+lock[\s-]?in\b",
            re.IGNORECASE,
        ),
        "elss_lock_in",
    ),
    # --- Scheme facts ---
    (
        re.compile(
            r"\b(?:expense\s+ratio|total\s+expense\s+ratio|\bter\b|annual\s+charges?)\b",
            re.IGNORECASE,
        ),
        "expense_ratio",
    ),
    (
        re.compile(
            r"\bexit\s+load\b|"
            r"\bcharges?\s+to\s+leave\b|"
            r"\bleave\s+(?:the\s+)?fund\s+early\b|"
            r"\bearly\s+(?:exit|redemption)\s+(?:fee|charge|load|penalty)\b|"
            r"\bredemption\s+(?:fee|charge|load)\b",
            re.IGNORECASE,
        ),
        "exit_load",
    ),
    (
        re.compile(r"\bmin(?:imum)?\s+sip\b|\bsip\s+minimum\b|\bminimum\s+sip\b", re.IGNORECASE),
        "min_sip",
    ),
    (
        re.compile(
            r"\bmin(?:imum)?\s+lumpsum\b|\blumpsum\s+minimum\b|\bminimum\s+(?:investment|lumpsum)\b",
            re.IGNORECASE,
        ),
        "min_lumpsum",
    ),
    (
        re.compile(r"\block[\s-]?in(?:\s+period)?\b", re.IGNORECASE),
        "lock_in_period",
    ),
    (re.compile(r"\briskometer\b|\brisk\s+(?:level|category|rating)\b", re.IGNORECASE), "riskometer"),
    (
        re.compile(
            r"\bbenchmark(?:\s+index)?\b|\btotal\s+return\s+index\b|\btri\b",
            re.IGNORECASE,
        ),
        "benchmark_index",
    ),
    (
        re.compile(r"\binvestment\s+objective\b|\bscheme\s+objective\b|\bfund\s+objective\b", re.IGNORECASE),
        "investment_objective",
    ),
    (re.compile(r"\bfund\s+manager\b", re.IGNORECASE), "fund_manager"),
    (re.compile(r"\blaunch\s+date\b|\binception\b", re.IGNORECASE), "launch_date"),
    (re.compile(r"\bstamp\s+duty\b", re.IGNORECASE), "stamp_duty"),
    (re.compile(r"\baum\b|\bassets under management\b", re.IGNORECASE), "aum"),
    (
        re.compile(r"\bnavs?\b|\bnet\s+asset\s+value\b|\bunit\s+price\b", re.IGNORECASE),
        "nav",
    ),
)

_MULTI_ATTR_RE = re.compile(
    r"\btell me about\b|\boverview\b|\bkey facts?\b|\ball (?:the )?details\b",
    re.IGNORECASE,
)

# Categories that qualify for the dense disagreement guard (atomic / regulatory facts).
_DENSE_GUARD_DOC_TYPES = frozenset({"scheme_fact", "regulatory", "procedural"})


class RankedHit(BaseModel):
    """One ranked hit from dense or BM25 before fusion."""

    chunk_id: str
    rank: int = Field(..., ge=1)
    score: float = 0.0
    channel: str


class RetrievedChunk(BaseModel):
    """Chunk passed to the grounded generator after consolidation."""

    chunk_id: str
    text: str
    source_url: str
    last_updated: str
    scheme_slug: str
    scheme_name: str = ""
    amc: str = ""
    doc_type: str
    fact_category: str = ""
    source_authority: str
    fused_score: float
    as_of: Optional[str] = None
    needs_review: bool = False


class RetrievalResult(BaseModel):
    """Hybrid retrieval outcome for one rewritten query."""

    query: str
    scheme_slug: Optional[str] = None
    chunks: List[RetrievedChunk] = Field(default_factory=list)
    source_url: Optional[str] = None
    last_updated: Optional[str] = None
    detected_fact_categories: List[str] = Field(default_factory=list)
    dense_hit_ids: List[str] = Field(default_factory=list)
    bm25_hit_ids: List[str] = Field(default_factory=list)
    reason: str = "ok"


@dataclass
class _ScoredChunk:
    chunk: CorpusChunk
    fused_score: float
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None


def detect_fact_categories(query: str) -> List[str]:
    """Map query keywords to ``fact_category`` values for metadata boosting."""
    hits: List[str] = []
    for pattern, category in _FACT_CATEGORY_PATTERNS:
        if pattern.search(query) and category not in hits:
            hits.append(category)
    # ELSS lock-in queries should also boost scheme lock_in_period cards.
    if "elss_lock_in" in hits and "lock_in_period" not in hits:
        hits.append("lock_in_period")
    return hits


def is_multi_attr_query(query: str, fact_categories: Sequence[str]) -> bool:
    """True for overview / multi-attribute intents."""
    return bool(_MULTI_ATTR_RE.search(query)) or len(fact_categories) >= 2


def rrf_fuse(
    ranked_lists: Sequence[Sequence[str]],
    *,
    k: int = RRF_K,
) -> Dict[str, float]:
    """Reciprocal Rank Fusion over ordered chunk-id lists (rank 1 = best)."""
    scores: Dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


def _scheme_where(scheme_slug: Optional[str]) -> Optional[Dict[str, Any]]:
    if not scheme_slug or scheme_slug == "*":
        return None
    return {
        "$or": [
            {"scheme_slug": scheme_slug},
            {"scheme_slug": "*"},
        ]
    }


def _chunk_matches_scheme(chunk: CorpusChunk, scheme_slug: Optional[str]) -> bool:
    if not scheme_slug or scheme_slug == "*":
        return True
    return chunk.scheme_slug in {scheme_slug, "*"}


def _authority_rank(authority: str) -> int:
    return _AUTHORITY_RANK.get(authority, 99)


class BM25Searcher:
    """In-memory BM25 over chunk ``embed_text`` tokens."""

    def __init__(self, chunks: Sequence[CorpusChunk], tokenized_corpus: Sequence[Sequence[str]]) -> None:
        if len(chunks) != len(tokenized_corpus):
            raise ValueError("BM25 corpus length does not match chunks.jsonl")
        self.chunks: List[CorpusChunk] = list(chunks)
        self._by_id: Dict[str, CorpusChunk] = {c.chunk_id: c for c in self.chunks}
        self._bm25 = BM25Okapi([list(tokens) for tokens in tokenized_corpus])

    @classmethod
    def from_files(
        cls,
        chunks_path: Path,
        bm25_path: Path,
        *,
        expected_embedding_model: str,
    ) -> "BM25Searcher":
        chunks = load_chunks_jsonl(chunks_path)
        payload = json.loads(bm25_path.read_text(encoding="utf-8"))
        model = payload.get("embedding_model")
        if model and model != expected_embedding_model:
            raise RuntimeError(
                f"BM25 corpus embedding_model={model!r} does not match "
                f"settings embedding_model={expected_embedding_model!r}"
            )
        chunk_ids = payload["chunk_ids"]
        tokenized = payload["tokenized_corpus"]
        if chunk_ids != [c.chunk_id for c in chunks]:
            # Reorder tokens to match chunks.jsonl if both sets match.
            id_to_tokens = dict(zip(chunk_ids, tokenized))
            if set(id_to_tokens) != {c.chunk_id for c in chunks}:
                raise RuntimeError("BM25 chunk_ids do not match chunks.jsonl")
            tokenized = [id_to_tokens[c.chunk_id] for c in chunks]
        return cls(chunks, tokenized)

    def get(self, chunk_id: str) -> Optional[CorpusChunk]:
        return self._by_id.get(chunk_id)

    def search(
        self,
        query: str,
        *,
        top_k: int = BM25_TOP_K,
        scheme_slug: Optional[str] = None,
    ) -> List[RankedHit]:
        tokens = tokenize_for_bm25(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits: List[RankedHit] = []
        for idx in ranked_idx:
            chunk = self.chunks[idx]
            if not _chunk_matches_scheme(chunk, scheme_slug):
                continue
            if scores[idx] <= 0:
                continue
            hits.append(
                RankedHit(
                    chunk_id=chunk.chunk_id,
                    rank=len(hits) + 1,
                    score=float(scores[idx]),
                    channel="bm25",
                )
            )
            if len(hits) >= top_k:
                break
        return hits


class HybridRetriever:
    """Dense + BM25 hybrid search with single-source consolidation."""

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        embeddings: Optional[EmbeddingService] = None,
        bm25: Optional[BM25Searcher] = None,
        collection=None,
        chunks_by_id: Optional[Dict[str, CorpusChunk]] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embeddings = embeddings or get_embedding_service()
        self._collection = collection
        self._bm25 = bm25
        self._chunks_by_id = chunks_by_id

        if self._bm25 is None or self._chunks_by_id is None:
            bm25_path = Path(self.settings.processed_chunks_path).parent / BM25_CORPUS_FILENAME
            loaded = BM25Searcher.from_files(
                Path(self.settings.processed_chunks_path),
                bm25_path,
                expected_embedding_model=self.settings.embedding_model,
            )
            self._bm25 = self._bm25 or loaded
            self._chunks_by_id = self._chunks_by_id or dict(loaded._by_id)

        if self._collection is None:
            _, self._collection = get_or_create_collection(self.settings)
        assert_collection_compatible(self._collection, self.settings)
        self._assert_runtime_embedding_contract()

    def _assert_runtime_embedding_contract(self) -> None:
        if self.embeddings.model_name != self.settings.embedding_model:
            raise RuntimeError(
                f"EmbeddingService model {self.embeddings.model_name!r} does not match "
                f"settings {self.settings.embedding_model!r}"
            )
        if self.embeddings.dimension != EMBEDDING_DIMENSION:
            raise RuntimeError(
                f"Embedding dimension {self.embeddings.dimension} != {EMBEDDING_DIMENSION}"
            )

    def dense_search(
        self,
        query: str,
        *,
        top_k: int = DENSE_TOP_K,
        scheme_slug: Optional[str] = None,
    ) -> List[RankedHit]:
        vector = self.embeddings.embed_query(query)
        if len(vector) != EMBEDDING_DIMENSION:
            raise RuntimeError(
                f"Query embedding dim {len(vector)} != {EMBEDDING_DIMENSION}"
            )
        where = _scheme_where(scheme_slug)
        kwargs: Dict[str, Any] = {
            "query_embeddings": [vector],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where is not None:
            # Request extra results then filter — Chroma $or + small corpora is fine,
            # but n_results applies after where, so bump when including "*".
            kwargs["n_results"] = min(top_k * 2, max(top_k, 12))
            kwargs["where"] = where

        result = self._collection.query(**kwargs)
        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        hits: List[RankedHit] = []
        for chunk_id, distance in zip(ids, distances):
            chunk = self._chunks_by_id.get(chunk_id)
            if chunk is None:
                continue
            if not _chunk_matches_scheme(chunk, scheme_slug):
                continue
            # Cosine space: lower distance = closer. Convert to similarity for debug.
            similarity = 1.0 - float(distance) if distance is not None else 0.0
            hits.append(
                RankedHit(
                    chunk_id=chunk_id,
                    rank=len(hits) + 1,
                    score=similarity,
                    channel="dense",
                )
            )
            if len(hits) >= top_k:
                break
        return hits

    def bm25_search(
        self,
        query: str,
        *,
        top_k: int = BM25_TOP_K,
        scheme_slug: Optional[str] = None,
    ) -> List[RankedHit]:
        assert self._bm25 is not None
        return self._bm25.search(query, top_k=top_k, scheme_slug=scheme_slug)

    def _find_scheme_profile(self, scheme_slug: str) -> Optional[CorpusChunk]:
        assert self._chunks_by_id is not None
        for chunk in self._chunks_by_id.values():
            if (
                chunk.scheme_slug == scheme_slug
                and chunk.doc_type == "scheme_profile"
                and chunk.fact_category == "scheme_profile"
            ):
                return chunk
        return None

    def _inject_scheme_profile(
        self,
        fused: Dict[str, float],
        *,
        scheme_slug: Optional[str],
        multi_attr: bool,
    ) -> Dict[str, float]:
        """Force-include the scheme profile when overview / multi-attr intent is set."""
        if not multi_attr or not scheme_slug or scheme_slug == "*":
            return fused
        profile = self._find_scheme_profile(scheme_slug)
        if profile is None:
            return fused
        out = dict(fused)
        current = out.get(profile.chunk_id, 0.0)
        out[profile.chunk_id] = max(current, SCHEME_PROFILE_INJECT_SCORE) + FACT_CATEGORY_BOOST
        return out

    def _apply_dense_disagreement_guard(
        self,
        fused: Dict[str, float],
        *,
        dense_hits: Sequence[RankedHit],
        bm25_hits: Sequence[RankedHit],
    ) -> Dict[str, float]:
        """Boost dense rank-1 when BM25 prefers a different category with weak overlap."""
        if not dense_hits or not bm25_hits:
            return fused
        dense_top = dense_hits[0]
        bm25_top = bm25_hits[0]
        dense_chunk = self._chunks_by_id.get(dense_top.chunk_id) if self._chunks_by_id else None
        bm25_chunk = self._chunks_by_id.get(bm25_top.chunk_id) if self._chunks_by_id else None
        if dense_chunk is None or bm25_chunk is None:
            return fused
        if dense_chunk.doc_type not in _DENSE_GUARD_DOC_TYPES:
            return fused
        if dense_chunk.fact_category == bm25_chunk.fact_category:
            return fused
        # Prefer dense when its cosine similarity is clearly ahead of a weak BM25 match,
        # or when BM25's top category differs and dense similarity is solid.
        if dense_top.score < 0.60:
            return fused
        # If BM25 also ranked the dense winner highly, no disagreement to resolve.
        bm25_rank_of_dense = next(
            (h.rank for h in bm25_hits if h.chunk_id == dense_top.chunk_id),
            None,
        )
        if bm25_rank_of_dense is not None and bm25_rank_of_dense <= 2:
            return fused
        out = dict(fused)
        out[dense_top.chunk_id] = out.get(dense_top.chunk_id, 0.0) + DENSE_DISAGREEMENT_BOOST
        logger.debug(
            "dense disagreement guard: boosted %s (%s) over bm25 %s (%s)",
            dense_chunk.chunk_id,
            dense_chunk.fact_category,
            bm25_chunk.chunk_id,
            bm25_chunk.fact_category,
        )
        return out

    def _apply_metadata_boosts(
        self,
        fused: Dict[str, float],
        *,
        query: str,
        fact_categories: Sequence[str],
        multi_attr: bool,
    ) -> Dict[str, float]:
        boosted = dict(fused)
        for chunk_id, score in fused.items():
            chunk = self._chunks_by_id.get(chunk_id) if self._chunks_by_id else None
            if chunk is None:
                continue
            if fact_categories and chunk.fact_category in fact_categories:
                boosted[chunk_id] = score + FACT_CATEGORY_BOOST
            elif (
                chunk.doc_type == "scheme_profile"
                and fact_categories
                and not multi_attr
            ):
                # Single-attribute queries should prefer atomic fact cards.
                boosted[chunk_id] = score - SCHEME_PROFILE_PENALTY
            elif multi_attr and chunk.doc_type == "scheme_profile":
                boosted[chunk_id] = score + FACT_CATEGORY_BOOST
        return boosted

    def consolidate_single_source(
        self,
        scored: Sequence[_ScoredChunk],
        *,
        max_chunks: int = MAX_CONTEXT_CHUNKS,
        min_source_score: float = MIN_SOURCE_SCORE,
    ) -> Tuple[List[RetrievedChunk], Optional[str], Optional[str], str]:
        """Pick one ``source_url`` by max member score; return up to ``max_chunks`` from it."""
        if not scored:
            return [], None, None, "no_candidates"

        groups: Dict[str, List[_ScoredChunk]] = {}
        for item in scored:
            groups.setdefault(item.chunk.source_url, []).append(item)

        def group_key(url: str) -> Tuple[float, int, str]:
            members = groups[url]
            # Max member score — summing lets many weak FAQ hits on one Groww scheme
            # URL beat fewer strong procedural hits (e.g. MF Central capital gains).
            best = max(m.fused_score for m in members)
            best_auth = min(_authority_rank(m.chunk.source_authority) for m in members)
            return (best, -best_auth, url)

        ranked_urls = sorted(groups.keys(), key=group_key, reverse=True)
        winner = ranked_urls[0]
        winner_score = max(m.fused_score for m in groups[winner])
        if winner_score < min_source_score:
            return [], None, None, "below_relevance_threshold"

        members = sorted(groups[winner], key=lambda m: m.fused_score, reverse=True)
        selected = members[:max_chunks]
        chunks = [
            RetrievedChunk(
                chunk_id=m.chunk.chunk_id,
                text=m.chunk.text,
                source_url=m.chunk.source_url,
                last_updated=m.chunk.last_updated,
                scheme_slug=m.chunk.scheme_slug,
                scheme_name=m.chunk.scheme_name,
                amc=m.chunk.amc,
                doc_type=m.chunk.doc_type,
                fact_category=m.chunk.fact_category,
                source_authority=m.chunk.source_authority,
                fused_score=round(m.fused_score, 6),
                as_of=m.chunk.as_of,
                needs_review=m.chunk.needs_review,
            )
            for m in selected
        ]
        last_updated = chunks[0].last_updated
        return chunks, winner, last_updated, "ok"

    def retrieve(
        self,
        query: str,
        *,
        scheme_slug: Optional[str] = None,
        top_k_dense: int = DENSE_TOP_K,
        top_k_bm25: int = BM25_TOP_K,
        max_chunks: int = MAX_CONTEXT_CHUNKS,
        min_source_score: float = MIN_SOURCE_SCORE,
    ) -> RetrievalResult:
        """Run dense + BM25 in parallel, fuse with RRF, consolidate to one source."""
        text = (query or "").strip()
        if not text:
            return RetrievalResult(query="", reason="empty_query")

        fact_categories = detect_fact_categories(text)
        multi_attr = is_multi_attr_query(text, fact_categories)

        with ThreadPoolExecutor(max_workers=2) as pool:
            dense_fut = pool.submit(
                self.dense_search, text, top_k=top_k_dense, scheme_slug=scheme_slug
            )
            bm25_fut = pool.submit(
                self.bm25_search, text, top_k=top_k_bm25, scheme_slug=scheme_slug
            )
            dense_hits = dense_fut.result()
            bm25_hits = bm25_fut.result()

        dense_ids = [h.chunk_id for h in dense_hits]
        bm25_ids = [h.chunk_id for h in bm25_hits]
        fused = rrf_fuse([dense_ids, bm25_ids])
        fused = self._apply_metadata_boosts(
            fused,
            query=text,
            fact_categories=fact_categories,
            multi_attr=multi_attr,
        )
        fused = self._inject_scheme_profile(
            fused, scheme_slug=scheme_slug, multi_attr=multi_attr
        )
        fused = self._apply_dense_disagreement_guard(
            fused, dense_hits=dense_hits, bm25_hits=bm25_hits
        )

        dense_rank = {h.chunk_id: h.rank for h in dense_hits}
        bm25_rank = {h.chunk_id: h.rank for h in bm25_hits}

        scored: List[_ScoredChunk] = []
        for chunk_id, score in fused.items():
            chunk = self._chunks_by_id.get(chunk_id) if self._chunks_by_id else None
            if chunk is None:
                continue
            if not _chunk_matches_scheme(chunk, scheme_slug):
                continue
            scored.append(
                _ScoredChunk(
                    chunk=chunk,
                    fused_score=score,
                    dense_rank=dense_rank.get(chunk_id),
                    bm25_rank=bm25_rank.get(chunk_id),
                )
            )
        scored.sort(key=lambda s: s.fused_score, reverse=True)

        chunks, source_url, last_updated, reason = self.consolidate_single_source(
            scored,
            max_chunks=max_chunks,
            min_source_score=min_source_score,
        )
        return RetrievalResult(
            query=text,
            scheme_slug=scheme_slug,
            chunks=chunks,
            source_url=source_url,
            last_updated=last_updated,
            detected_fact_categories=fact_categories,
            dense_hit_ids=dense_ids,
            bm25_hit_ids=bm25_ids,
            reason=reason,
        )


@lru_cache(maxsize=1)
def get_hybrid_retriever() -> HybridRetriever:
    """Process-wide cached retriever (asserts Chroma metadata on first load)."""
    return HybridRetriever()
