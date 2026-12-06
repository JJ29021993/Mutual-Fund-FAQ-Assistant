"""Unit and corpus smoke tests for Phase 3 Task 2 hybrid retrieval."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence
from unittest.mock import MagicMock

import pytest

from backend.app.config import EMBEDDING_DIMENSION, get_settings
from backend.app.rag.chunk_models import CorpusChunk
from backend.app.rag.embeddings import EmbeddingService
from backend.app.rag.hybrid_retriever import (
    BM25_TOP_K,
    DENSE_TOP_K,
    MAX_CONTEXT_CHUNKS,
    BM25Searcher,
    HybridRetriever,
    _ScoredChunk,
    detect_fact_categories,
    is_multi_attr_query,
    rrf_fuse,
)
from backend.app.rag.indexing import (
    BM25_CORPUS_FILENAME,
    assert_collection_compatible,
    get_or_create_collection,
)

# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def test_rrf_fuse_prefers_consensus() -> None:
    scores = rrf_fuse(
        [
            ["b", "a", "c"],
            ["b", "d", "a"],
        ],
        k=60,
    )
    # b is rank-1 in both lists; a appears in both but lower.
    assert scores["b"] > scores["a"] > scores["c"]
    assert scores["b"] > scores["d"]
    assert "d" in scores


@pytest.mark.parametrize(
    "query,expected",
    [
        ("What is the expense ratio of HDFC Mid Cap?", ["expense_ratio"]),
        ("TER of Quantum Flexi Cap", ["expense_ratio"]),
        ("exit load?", ["exit_load"]),
        ("charges to leave the fund early", ["exit_load"]),
        ("minimum SIP amount", ["min_sip"]),
        ("lock-in period for ELSS", ["elss_lock_in", "lock_in_period"]),
        ("riskometer level", ["riskometer"]),
        ("What is the benchmark index?", ["benchmark_index"]),
        ("How do I download capital gains?", ["capital_gains_report"]),
        ("download my CAS statement", ["cas_statement"]),
        ("How do I download my account statement?", ["account_statement"]),
        ("How do I download my account statement / CAS?", ["cas_statement", "account_statement"]),
        ("How to redeem mutual fund units?", ["how_to_redeem"]),
        ("How to invest in a mutual fund?", ["how_to_invest"]),
        ("What is the NAV of HDFC Mid Cap?", ["nav"]),
        ("net asset value of Quantum Small Cap", ["nav"]),
        ("What is the AUM of HDFC Large Cap?", ["aum"]),
    ],
)
def test_detect_fact_categories(query: str, expected: List[str]) -> None:
    assert detect_fact_categories(query) == expected


def test_is_multi_attr_overview() -> None:
    assert is_multi_attr_query("Tell me about Quantum Small Cap", [])
    assert is_multi_attr_query("key facts", [])
    assert is_multi_attr_query("expense and exit load", ["expense_ratio", "exit_load"])
    assert not is_multi_attr_query("What is the expense ratio?", ["expense_ratio"])


def _chunk(
    chunk_id: str,
    *,
    text: str = "fact",
    source_url: str = "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
    scheme_slug: str = "hdfc-mid-cap-fund-direct-growth",
    fact_category: str = "expense_ratio",
    doc_type: str = "scheme_fact",
    authority: str = "groww",
) -> CorpusChunk:
    return CorpusChunk(
        chunk_id=chunk_id,
        doc_type=doc_type,  # type: ignore[arg-type]
        amc="HDFC Mutual Fund",
        scheme_slug=scheme_slug,
        scheme_name="HDFC Mid Cap Fund Direct Growth",
        plan_type="Direct - Growth",
        category="Mid Cap",
        fact_category=fact_category,
        text=text,
        embed_text=text,
        source_url=source_url,
        source_authority=authority,  # type: ignore[arg-type]
        last_updated="2026-11-29",
    )


def test_single_source_consolidation_picks_one_url() -> None:
    groww = "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
    amfi = "https://www.amfiindia.com/investor-corner/knowledge-center/what-are-mutual-funds-new.html"
    scored = [
        _ScoredChunk(chunk=_chunk("g1", source_url=groww, text="TER 0.73%"), fused_score=0.04),
        _ScoredChunk(chunk=_chunk("g2", source_url=groww, fact_category="exit_load", text="exit"), fused_score=0.02),
        _ScoredChunk(
            chunk=_chunk("a1", source_url=amfi, scheme_slug="*", authority="amfi", text="edu"),
            fused_score=0.03,
        ),
    ]
    retriever = HybridRetriever.__new__(HybridRetriever)
    chunks, url, last_updated, reason = HybridRetriever.consolidate_single_source(
        retriever, scored, max_chunks=3, min_source_score=0.01
    )
    assert reason == "ok"
    assert url == groww  # max score 0.04 > amfi 0.03
    assert last_updated == "2026-11-29"
    assert len(chunks) == 2
    assert {c.source_url for c in chunks} == {groww}


def test_single_source_uses_max_not_sum() -> None:
    """Many weak Groww FAQ hits must not beat one strong MF Central hit."""
    groww_scheme = "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
    mfcentral = "https://www.mfcentral.com/"
    scored = [
        _ScoredChunk(
            chunk=_chunk(
                "cg",
                source_url=mfcentral,
                scheme_slug="*",
                fact_category="capital_gains_report",
                doc_type="procedural",
                authority="mfcentral",
                text="capital gains",
            ),
            fused_score=0.0325,
        ),
        _ScoredChunk(
            chunk=_chunk(
                "cas",
                source_url=mfcentral,
                scheme_slug="*",
                fact_category="cas_statement",
                doc_type="procedural",
                authority="mfcentral",
                text="cas",
            ),
            fused_score=0.0323,
        ),
        _ScoredChunk(
            chunk=_chunk(
                "r1",
                source_url=groww_scheme,
                scheme_slug="*",
                fact_category="how_to_redeem",
                doc_type="procedural",
                text="redeem",
            ),
            fused_score=0.0310,
        ),
        _ScoredChunk(
            chunk=_chunk(
                "r2",
                source_url=groww_scheme,
                scheme_slug="*",
                fact_category="sip_vs_lumpsum",
                doc_type="procedural",
                text="sip",
            ),
            fused_score=0.0308,
        ),
        _ScoredChunk(
            chunk=_chunk(
                "r3",
                source_url=groww_scheme,
                scheme_slug="*",
                fact_category="how_to_invest",
                doc_type="procedural",
                text="invest",
            ),
            fused_score=0.0305,
        ),
    ]
    # Sum(groww)=0.0923 > sum(mfcentral)=0.0648, but max(mfcentral)=0.0325 > max(groww)=0.0310
    retriever = HybridRetriever.__new__(HybridRetriever)
    chunks, url, _, reason = HybridRetriever.consolidate_single_source(
        retriever, scored, min_source_score=0.01
    )
    assert reason == "ok"
    assert url == mfcentral
    assert all(c.source_url == mfcentral for c in chunks)
    assert chunks[0].fact_category == "capital_gains_report"


def test_single_source_authority_tiebreak_on_equal_max() -> None:
    groww = "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
    amc = "https://www.quantumamc.com/equity-funds/quantum-elss-tax-saver-fund"
    scored = [
        _ScoredChunk(chunk=_chunk("g1", source_url=groww), fused_score=0.03),
        _ScoredChunk(
            chunk=_chunk(
                "a1",
                source_url=amc,
                scheme_slug="*",
                authority="amc",
                fact_category="elss_lock_in",
                doc_type="regulatory",
            ),
            fused_score=0.03,
        ),
    ]
    retriever = HybridRetriever.__new__(HybridRetriever)
    _, url, _, reason = HybridRetriever.consolidate_single_source(
        retriever, scored, min_source_score=0.01
    )
    assert reason == "ok"
    assert url == amc  # amc authority beats groww on equal max score


def test_single_source_below_threshold_returns_empty() -> None:
    scored = [
        _ScoredChunk(chunk=_chunk("g1"), fused_score=0.001),
    ]
    retriever = HybridRetriever.__new__(HybridRetriever)
    chunks, url, _, reason = HybridRetriever.consolidate_single_source(
        retriever, scored, min_source_score=0.012
    )
    assert reason == "below_relevance_threshold"
    assert chunks == []
    assert url is None


# ---------------------------------------------------------------------------
# BM25 against the real corpus (no embedding model)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def bm25_searcher() -> BM25Searcher:
    settings = get_settings()
    bm25_path = Path(settings.processed_chunks_path).parent / BM25_CORPUS_FILENAME
    return BM25Searcher.from_files(
        Path(settings.processed_chunks_path),
        bm25_path,
        expected_embedding_model=settings.embedding_model,
    )


def test_bm25_finds_expense_ratio(bm25_searcher: BM25Searcher) -> None:
    hits = bm25_searcher.search(
        "expense ratio TER of HDFC Mid Cap Fund Direct Growth",
        top_k=6,
        scheme_slug="hdfc-mid-cap-fund-direct-growth",
    )
    assert hits
    top = bm25_searcher.get(hits[0].chunk_id)
    assert top is not None
    assert top.scheme_slug in {"hdfc-mid-cap-fund-direct-growth", "*"}
    assert top.fact_category == "expense_ratio" or "0.73%" in top.text


def test_bm25_scheme_filter_excludes_other_amc(bm25_searcher: BM25Searcher) -> None:
    hits = bm25_searcher.search(
        "small cap exit load",
        top_k=6,
        scheme_slug="hdfc-small-cap-fund-direct-growth",
    )
    assert hits
    for hit in hits:
        chunk = bm25_searcher.get(hit.chunk_id)
        assert chunk is not None
        assert chunk.scheme_slug in {"hdfc-small-cap-fund-direct-growth", "*"}


def test_bm25_procedural_star_slug_retrievable(bm25_searcher: BM25Searcher) -> None:
    hits = bm25_searcher.search(
        "ELSS statutory lock-in period three years",
        top_k=6,
        scheme_slug="quantum-elss-tax-saver-fund-direct-growth",
    )
    assert hits
    texts = []
    for hit in hits:
        chunk = bm25_searcher.get(hit.chunk_id)
        assert chunk is not None
        assert chunk.scheme_slug in {"quantum-elss-tax-saver-fund-direct-growth", "*"}
        texts.append(chunk.text.lower())
    assert any("lock" in t or "elss" in t for t in texts)


# ---------------------------------------------------------------------------
# HybridRetriever with mocked dense channel
# ---------------------------------------------------------------------------


class _FakeEmbeddings(EmbeddingService):
    def __init__(self) -> None:
        super().__init__()

    def embed_query(self, query: str) -> List[float]:
        return [0.0] * EMBEDDING_DIMENSION


def _make_retriever_with_fake_dense(
    bm25_searcher: BM25Searcher,
    dense_ids: Sequence[str],
    *,
    dense_scores: Sequence[float] | None = None,
) -> HybridRetriever:
    settings = get_settings()
    collection = MagicMock()
    collection.metadata = {
        "hnsw:space": "cosine",
        "embedding_model": settings.embedding_model,
        "embedding_dimension": EMBEDDING_DIMENSION,
    }
    sims = list(dense_scores) if dense_scores is not None else [0.9] * len(dense_ids)
    # Chroma returns distances; hybrid converts similarity = 1 - distance.
    distances = [1.0 - s for s in sims]
    collection.query.return_value = {
        "ids": [list(dense_ids)],
        "distances": [distances],
        "documents": [[""] * len(dense_ids)],
        "metadatas": [[{}] * len(dense_ids)],
    }
    return HybridRetriever(
        settings=settings,
        embeddings=_FakeEmbeddings(),
        bm25=bm25_searcher,
        collection=collection,
        chunks_by_id=dict(bm25_searcher._by_id),
    )


def test_hybrid_retrieve_single_source_and_fact_boost(bm25_searcher: BM25Searcher) -> None:
    # Seed dense with a few mid-cap facts; BM25 will also hit expense_ratio hard.
    dense_seed = [
        "hdfc-mid-cap-fund-direct-growth:exit_load:b5d17b84",
        "hdfc-mid-cap-fund-direct-growth:expense_ratio:f6cc85b9",
        "hdfc-mid-cap-fund-direct-growth:min_sip:5aa4db3e",
    ]
    # Keep only IDs that exist in the corpus.
    dense_ids = [cid for cid in dense_seed if bm25_searcher.get(cid)]
    assert len(dense_ids) >= 2

    retriever = _make_retriever_with_fake_dense(bm25_searcher, dense_ids)
    result = retriever.retrieve(
        "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
        scheme_slug="hdfc-mid-cap-fund-direct-growth",
    )
    assert result.reason == "ok"
    assert result.source_url is not None
    assert result.last_updated == "2026-11-29"
    assert 1 <= len(result.chunks) <= MAX_CONTEXT_CHUNKS
    assert {c.source_url for c in result.chunks} == {result.source_url}
    assert "expense_ratio" in result.detected_fact_categories
    assert any(c.fact_category == "expense_ratio" for c in result.chunks)


def test_overview_force_injects_scheme_profile(bm25_searcher: BM25Searcher) -> None:
    """Profile must enter context even when absent from dense/BM25 top-k."""
    # Seed dense with non-profile atomic cards only.
    dense_seed = [
        cid
        for cid in bm25_searcher._by_id
        if cid.startswith("quantum-small-cap-fund-direct-growth:")
        and "scheme_profile" not in cid
    ][:4]
    assert dense_seed
    retriever = _make_retriever_with_fake_dense(bm25_searcher, dense_seed)
    result = retriever.retrieve(
        "Tell me about Quantum Small Cap Fund Direct Growth",
        scheme_slug="quantum-small-cap-fund-direct-growth",
    )
    assert result.reason == "ok"
    assert any(c.doc_type == "scheme_profile" for c in result.chunks), (
        f"expected scheme_profile in {[c.fact_category for c in result.chunks]}"
    )


def test_chroma_collection_metadata_matches_settings() -> None:
    settings = get_settings()
    _, collection = get_or_create_collection(settings)
    assert_collection_compatible(collection, settings)
    assert collection.count() >= 100


def test_hybrid_retriever_rejects_mismatched_collection_metadata(
    bm25_searcher: BM25Searcher,
) -> None:
    settings = get_settings()
    collection = MagicMock()
    collection.metadata = {
        "hnsw:space": "l2",
        "embedding_model": "all-MiniLM-L6-v2",
        "embedding_dimension": 384,
    }
    with pytest.raises(RuntimeError, match="Chroma collection metadata"):
        HybridRetriever(
            settings=settings,
            embeddings=_FakeEmbeddings(),
            bm25=bm25_searcher,
            collection=collection,
            chunks_by_id=dict(bm25_searcher._by_id),
        )


# ---------------------------------------------------------------------------
# Live smoke (real dense + BM25) — FAQ categories + regression probes
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def live_retriever() -> HybridRetriever:
    return HybridRetriever()


@pytest.mark.parametrize(
    "query,scheme_slug,expected_fact",
    [
        (
            "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
            "hdfc-mid-cap-fund-direct-growth",
            "expense_ratio",
        ),
        (
            "What is the exit load of HDFC Mid Cap Fund Direct Growth?",
            "hdfc-mid-cap-fund-direct-growth",
            "exit_load",
        ),
        (
            "What is the minimum SIP for HDFC Mid Cap Fund Direct Growth?",
            "hdfc-mid-cap-fund-direct-growth",
            "min_sip",
        ),
        (
            "What is the lock-in period for Quantum ELSS Tax Saver Fund Direct Growth?",
            "quantum-elss-tax-saver-fund-direct-growth",
            "lock_in_period",
        ),
        (
            "What is the riskometer of Quantum Small Cap Fund Direct Growth?",
            "quantum-small-cap-fund-direct-growth",
            "riskometer",
        ),
        (
            "What is the benchmark of HDFC Large Cap Fund Direct Growth?",
            "hdfc-large-cap-fund-direct-growth",
            "benchmark_index",
        ),
    ],
)
def test_live_hybrid_faq_categories(
    live_retriever: HybridRetriever,
    query: str,
    scheme_slug: str,
    expected_fact: str,
) -> None:
    result = live_retriever.retrieve(query, scheme_slug=scheme_slug)
    assert result.reason == "ok"
    assert result.source_url
    assert len(result.chunks) <= MAX_CONTEXT_CHUNKS
    assert all(c.source_url == result.source_url for c in result.chunks)
    assert all(
        c.scheme_slug in {scheme_slug, "*"} for c in result.chunks
    )
    assert any(
        c.fact_category == expected_fact or expected_fact.replace("_", " ") in c.text.lower()
        for c in result.chunks
    ), f"expected {expected_fact} in {[c.fact_category for c in result.chunks]}"


def test_live_procedural_or_regulatory_retrieval(live_retriever: HybridRetriever) -> None:
    result = live_retriever.retrieve(
        "What is the ELSS statutory lock-in period?",
        scheme_slug=None,
    )
    assert result.reason == "ok"
    assert result.chunks
    assert result.source_url
    joined = " ".join(c.text.lower() for c in result.chunks)
    assert "lock" in joined or "elss" in joined


@pytest.mark.parametrize(
    "query",
    [
        "How do I download my mutual fund capital gains statement?",
        "How do I download my account statement / CAS?",
        "How do I download my CAS?",
    ],
)
def test_live_capital_gains_not_hdfc_midcap_faq(
    live_retriever: HybridRetriever,
    query: str,
) -> None:
    """Procedural queries must not consolidate to the Groww Mid Cap FAQ trio."""
    result = live_retriever.retrieve(query, scheme_slug=None)
    assert result.reason == "ok"
    assert result.source_url
    assert "hdfc-mid-cap-fund-direct-growth" not in (result.source_url or "")
    assert any(
        host in (result.source_url or "")
        for host in ("mfcentral.com", "groww.in/help")
    ), f"unexpected source_url={result.source_url}"
    banned = {"how_to_redeem", "how_to_invest", "sip_vs_lumpsum"}
    assert not any(c.fact_category in banned for c in result.chunks)


def test_live_overview_includes_scheme_profile(live_retriever: HybridRetriever) -> None:
    result = live_retriever.retrieve(
        "Tell me about Quantum Small Cap Fund Direct Growth",
        scheme_slug="quantum-small-cap-fund-direct-growth",
    )
    assert result.reason == "ok"
    assert any(c.doc_type == "scheme_profile" for c in result.chunks), (
        f"expected scheme_profile, got {[c.fact_category for c in result.chunks]}"
    )


def test_live_exit_load_paraphrase(live_retriever: HybridRetriever) -> None:
    result = live_retriever.retrieve(
        "charges to leave the fund early",
        scheme_slug="hdfc-mid-cap-fund-direct-growth",
    )
    assert result.reason == "ok"
    assert result.chunks
    assert result.chunks[0].fact_category == "exit_load", (
        f"expected exit_load top, got {[c.fact_category for c in result.chunks]}"
    )


def test_top_k_constants() -> None:
    assert DENSE_TOP_K == 6
    assert BM25_TOP_K == 6
    assert MAX_CONTEXT_CHUNKS == 3
