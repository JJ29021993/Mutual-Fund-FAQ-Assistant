"""Unit tests for Phase 1 Task 4 embedding contract and chunk builders."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.app.config import (
    BGE_QUERY_INSTRUCTION_PREFIX,
    EMBEDDING_DIMENSION,
    PROJECT_ROOT,
    get_settings,
)
from backend.app.manifest_schema import load_sources_manifest
from backend.app.rag.chunk_models import TIER1_FACT_CATEGORIES
from backend.app.rag.embeddings import EmbeddingService
from backend.app.rag.indexing import BM25_CORPUS_FILENAME, load_chunks_jsonl, tokenize_for_bm25
from scripts.build_chunks import build_all_chunks
from scripts.verify_corpus import verify_bm25_corpus


def test_settings_pin_bge_small_en_v1_5() -> None:
    settings = get_settings()
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.chroma_distance_metric == "cosine"
    assert settings.chroma_collection_name == "mf_faq_chunks"
    assert EMBEDDING_DIMENSION == 384
    assert BGE_QUERY_INSTRUCTION_PREFIX.startswith("Represent this sentence")


def test_embed_query_uses_bge_instruction_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    service = EmbeddingService()
    captured: dict = {}

    class FakeModel:
        max_seq_length = 512

        def encode(self, texts, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True):
            captured["texts"] = texts if isinstance(texts, list) else [texts]

            class Vec:
                def tolist(self):
                    return [0.0] * EMBEDDING_DIMENSION

            if isinstance(texts, list):
                return [Vec() for _ in texts]
            return Vec()

    monkeypatch.setattr(service, "_load_model", lambda: FakeModel())
    vector = service.embed_query("What is the expense ratio of HDFC Mid Cap?")
    assert len(vector) == EMBEDDING_DIMENSION
    assert captured["texts"][0].startswith(BGE_QUERY_INSTRUCTION_PREFIX)

    service.embed_documents(["doc one", "doc two"])
    assert captured["texts"] == ["doc one", "doc two"]


def test_build_tier1_chunks_from_normalized_schemes() -> None:
    manifest = load_sources_manifest(PROJECT_ROOT / "data" / "manifest" / "sources_manifest.json")
    normalized = PROJECT_ROOT / "data" / "processed" / "normalized_schemes.json"
    raw_dir = PROJECT_ROOT / "data" / "raw"
    assert normalized.exists()

    chunks, discarded = build_all_chunks(
        manifest=manifest,
        normalized_path=normalized,
        raw_dir=raw_dir,
    )
    tier1 = [
        c
        for c in chunks
        if c.doc_type == "scheme_fact" and c.fact_category in TIER1_FACT_CATEGORIES
    ]
    tier2 = [
        c
        for c in chunks
        if c.doc_type == "scheme_fact" and c.fact_category not in TIER1_FACT_CATEGORIES
    ]
    profiles = [c for c in chunks if c.doc_type == "scheme_profile"]
    procedural = [c for c in chunks if c.doc_type == "procedural"]
    regulatory = [c for c in chunks if c.doc_type == "regulatory"]

    assert len(tier1) == 80
    assert len(profiles) == 10
    assert len(tier2) >= 50  # fund_manager/launch/stamp/additional/aum/nav x ~10
    assert procedural or regulatory
    assert {c.fact_category for c in tier1} >= set(TIER1_FACT_CATEGORIES)

    flexi = next(
        c
        for c in tier1
        if c.scheme_slug == "quantum-flexi-cap-fund-direct-growth"
        and c.fact_category == "expense_ratio"
    )
    assert flexi.needs_review is True

    elss_exit = next(
        c
        for c in tier1
        if c.scheme_slug == "quantum-elss-tax-saver-fund-direct-growth"
        and c.fact_category == "exit_load"
    )
    assert "no exit load" in elss_exit.text.lower()
    assert "3-year" in elss_exit.text.lower() or "3 year" in elss_exit.text.lower()

    assert all(c.scheme_name in c.text for c in tier1)
    assert all(c.scheme_slug == "*" for c in procedural + regulatory)
    assert isinstance(discarded, list)


def test_bm25_tokenizer_keeps_currency_and_percent() -> None:
    tokens = tokenize_for_bm25("Expense ratio 0.79% SIP ₹100 INR rupees")
    assert "0.79%" in tokens
    assert "₹100" in tokens or "100" in tokens
    assert "expense" in tokens


def test_processed_bm25_corpus_matches_chunks_jsonl() -> None:
    chunks_path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    bm25_path = PROJECT_ROOT / "data" / "processed" / BM25_CORPUS_FILENAME
    if not chunks_path.exists() or not bm25_path.exists():
        pytest.skip("Processed corpus artifacts not built yet")
    chunks = load_chunks_jsonl(chunks_path)
    errors = verify_bm25_corpus(bm25_path, [c.chunk_id for c in chunks])
    assert errors == []
    payload = json.loads(bm25_path.read_text(encoding="utf-8"))
    assert len(payload["tokenized_corpus"]) == len(chunks)
