"""Corpus auditor for Phase 1 Task 4 exit criteria.

Validates ``chunks.jsonl`` coverage, allowlisted citations, exclusion patterns,
TER review flags, procedural topics, and ChromaDB embedding-contract metadata.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import (  # noqa: E402
    ALLOWED_DOMAINS,
    EMBEDDING_DIMENSION,
    EMBEDDING_MAX_SEQ_LENGTH,
    get_settings,
    is_url_allowed,
)
from backend.app.manifest_schema import load_sources_manifest  # noqa: E402
from backend.app.rag.chunk_models import (  # noqa: E402
    TIER1_FACT_CATEGORIES,
    CorpusChunk,
    make_volatile_chunk_id,
)
from backend.app.rag.embeddings import EmbeddingService  # noqa: E402
from backend.app.rag.indexing import (  # noqa: E402
    BM25_CORPUS_FILENAME,
    assert_collection_compatible,
    get_or_create_collection,
    load_chunks_jsonl,
)

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

logger = logging.getLogger("verify_corpus")

REQUIRED_PROCEDURAL_TOPICS = (
    "account_statement",
    "capital_gains_report",
    "cas_statement",
    "elss_lock_in",
    "riskometer",
)

EXCLUDED_PATTERNS = (
    re.compile(r"\bCAGR\b", re.I),
    re.compile(r"\bXIRR\b", re.I),
    re.compile(r"\boutperform", re.I),
    re.compile(r"\bcategory average\b", re.I),
    re.compile(r"\bgroww rating\b", re.I),
    re.compile(r"\brank within category\b", re.I),
)

# "return" is allowed inside "Total Return Index" / "total return index".
RETURN_PATTERN = re.compile(r"\breturns?\b", re.I)
TOTAL_RETURN_INDEX = re.compile(r"total return index", re.I)


def _ok_snapshot_urls(raw_dir: Path) -> Set[str]:
    meta_path = raw_dir / "snapshot_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return {
        snap["source_url"]
        for snap in meta.get("snapshots", [])
        if snap.get("ok") and snap.get("source_url")
    }


def _has_forbidden_return_language(text: str) -> bool:
    cleaned = TOTAL_RETURN_INDEX.sub(" ", text)
    return bool(RETURN_PATTERN.search(cleaned))


def _topic_matched(chunk: CorpusChunk, topic: str) -> bool:
    hay = f"{chunk.fact_category} {chunk.text} {chunk.embed_text}".lower()
    topic_aliases = {
        "account_statement": ("account statement", "holding statement", "elss statement"),
        "capital_gains_report": ("capital gains", "capital gain"),
        "cas_statement": ("cas", "consolidated account statement"),
        "elss_lock_in": ("elss", "lock-in", "lock in", "3 year"),
        "riskometer": ("riskometer", "risk level", "sebi risk"),
    }
    if topic in (chunk.fact_category or ""):
        return True
    return any(alias in hay for alias in topic_aliases.get(topic, (topic,)))


def verify_chunks(
    chunks: Sequence[CorpusChunk],
    *,
    scheme_slugs: Sequence[str],
    ok_urls: Set[str],
    embeddings: Optional[EmbeddingService] = None,
) -> List[str]:
    errors: List[str] = []
    ids = [c.chunk_id for c in chunks]
    if len(ids) != len(set(ids)):
        errors.append("Duplicate chunk_id values found.")

    text_to_ids: Dict[str, List[str]] = defaultdict(list)
    for c in chunks:
        text_to_ids[c.text].append(c.chunk_id)
    for text, matching_ids in text_to_ids.items():
        if len(matching_ids) > 1:
            # Intentional scheme_slug="*" dedupe still must not duplicate identical text.
            errors.append(
                f"Duplicate chunk text across ids {matching_ids}: {text[:80]!r}"
            )

    tier1 = [
        c
        for c in chunks
        if c.doc_type == "scheme_fact" and c.fact_category in TIER1_FACT_CATEGORIES
    ]
    profiles = [c for c in chunks if c.doc_type == "scheme_profile"]
    if len(tier1) != 80:
        errors.append(f"Expected 80 Tier-1 scheme_fact chunks, found {len(tier1)}.")
    if len(profiles) != 10:
        errors.append(f"Expected 10 scheme_profile chunks, found {len(profiles)}.")

    by_scheme_fact: Dict[str, Set[str]] = defaultdict(set)
    for c in tier1:
        by_scheme_fact[c.scheme_slug].add(c.fact_category)
        if c.scheme_name and c.scheme_name not in c.text:
            errors.append(
                f"scheme_fact {c.chunk_id} text missing scheme_name {c.scheme_name!r}."
            )
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", c.last_updated or ""):
            errors.append(f"Invalid last_updated on {c.chunk_id}: {c.last_updated!r}")

    for c in chunks:
        if c.doc_type == "scheme_fact" and c.fact_category not in TIER1_FACT_CATEGORIES:
            if c.scheme_name and c.scheme_name not in c.text:
                errors.append(
                    f"tier2 scheme_fact {c.chunk_id} text missing scheme_name "
                    f"{c.scheme_name!r}."
                )

    for slug in scheme_slugs:
        present = by_scheme_fact.get(slug, set())
        missing = set(TIER1_FACT_CATEGORIES) - present
        if missing:
            errors.append(f"Scheme {slug} missing fact categories: {sorted(missing)}")
        if not any(p.scheme_slug == slug for p in profiles):
            errors.append(f"Scheme {slug} missing scheme_profile chunk.")

    # Phase 7: every scheme must have a volatile NAV card with valid as_of.
    nav_by_slug = {
        c.scheme_slug: c
        for c in chunks
        if c.doc_type == "scheme_fact" and c.fact_category == "nav"
    }
    aum_by_slug = {
        c.scheme_slug: c
        for c in chunks
        if c.doc_type == "scheme_fact" and c.fact_category == "aum"
    }
    for slug in scheme_slugs:
        nav_chunk = nav_by_slug.get(slug)
        if nav_chunk is None:
            errors.append(f"Scheme {slug} missing volatile nav fact card.")
            continue
        if not nav_chunk.volatile:
            errors.append(f"nav card for {slug} must set volatile=true.")
        if not _ISO_DATE_RE.fullmatch(nav_chunk.as_of or ""):
            errors.append(
                f"nav card for {slug} requires as_of YYYY-MM-DD, got {nav_chunk.as_of!r}."
            )
        expected_id = make_volatile_chunk_id(slug, "nav")
        if nav_chunk.chunk_id != expected_id:
            errors.append(
                f"nav card for {slug} expected stable chunk_id {expected_id}, "
                f"got {nav_chunk.chunk_id}."
            )
        aum_chunk = aum_by_slug.get(slug)
        if aum_chunk is not None:
            if not aum_chunk.volatile:
                errors.append(f"aum card for {slug} must set volatile=true.")
            if aum_chunk.as_of and not _ISO_DATE_RE.fullmatch(aum_chunk.as_of):
                errors.append(
                    f"aum card for {slug} requires as_of YYYY-MM-DD, got {aum_chunk.as_of!r}."
                )
            expected_aum_id = make_volatile_chunk_id(slug, "aum")
            if aum_chunk.chunk_id != expected_aum_id:
                errors.append(
                    f"aum card for {slug} expected stable chunk_id {expected_aum_id}, "
                    f"got {aum_chunk.chunk_id}."
                )

    for c in chunks:
        if not is_url_allowed(c.source_url):
            errors.append(f"{c.chunk_id} source_url not allowlisted: {c.source_url}")
        if c.source_url not in ok_urls:
            errors.append(
                f"{c.chunk_id} source_url not in ok snapshots: {c.source_url}"
            )
        if c.factsheet_url and c.source_url == c.factsheet_url:
            # factsheet_url is a redirect pointer only; never the retrieval citation when it failed.
            pass
        for pattern in EXCLUDED_PATTERNS:
            if pattern.search(c.text):
                errors.append(f"{c.chunk_id} matches excluded pattern {pattern.pattern}.")
        if _has_forbidden_return_language(c.text):
            errors.append(f"{c.chunk_id} contains return language outside Total Return Index.")

    flexi_ter = [
        c
        for c in tier1
        if c.scheme_slug == "quantum-flexi-cap-fund-direct-growth"
        and c.fact_category == "expense_ratio"
    ]
    if flexi_ter and not flexi_ter[0].needs_review:
        errors.append(
            "Quantum Flexi Cap expense_ratio chunk must be needs_review=true until TER is verified."
        )

    for topic in REQUIRED_PROCEDURAL_TOPICS:
        if not any(
            c.doc_type in {"procedural", "regulatory"} and _topic_matched(c, topic)
            for c in chunks
        ):
            errors.append(f"Missing procedural/regulatory coverage for topic: {topic}")

    if embeddings is not None:
        for c in chunks:
            n_tokens = embeddings.token_length(c.embed_text)
            if n_tokens > EMBEDDING_MAX_SEQ_LENGTH:
                errors.append(
                    f"{c.chunk_id} embed_text has {n_tokens} tokens > "
                    f"{EMBEDDING_MAX_SEQ_LENGTH}."
                )

    return errors


def verify_normalized_volatile(
    normalized_path: Path,
    scheme_slugs: Sequence[str],
) -> List[str]:
    """Assert Phase 7 volatile fields are present on every scheme record."""
    errors: List[str] = []
    if not normalized_path.exists():
        return [f"Missing normalized schemes file: {normalized_path}"]
    try:
        payload = json.loads(normalized_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [f"normalized_schemes.json unreadable: {exc}"]

    schemes = {s.get("scheme_slug"): s for s in payload.get("schemes", [])}
    for slug in scheme_slugs:
        scheme = schemes.get(slug)
        if scheme is None:
            errors.append(f"normalized_schemes missing scheme {slug}.")
            continue
        if not scheme.get("nav"):
            errors.append(f"normalized_schemes {slug} missing nav.")
        nav_date = scheme.get("nav_date")
        if not _ISO_DATE_RE.fullmatch(nav_date or ""):
            errors.append(
                f"normalized_schemes {slug} nav_date must be YYYY-MM-DD, got {nav_date!r}."
            )
        # AUM is refreshed when the source publishes it.
        if scheme.get("aum"):
            aum_as_of = scheme.get("aum_as_of") or nav_date
            if not _ISO_DATE_RE.fullmatch(aum_as_of or ""):
                errors.append(
                    f"normalized_schemes {slug} aum_as_of must be YYYY-MM-DD, "
                    f"got {aum_as_of!r}."
                )
    return errors


def verify_bm25_corpus(bm25_path: Path, chunk_ids: Sequence[str]) -> List[str]:
    errors: List[str] = []
    if not bm25_path.exists():
        return [f"Missing BM25 corpus artifact: {bm25_path}"]
    try:
        payload = json.loads(bm25_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [f"BM25 corpus unreadable: {exc}"]

    bm25_ids = payload.get("chunk_ids") or []
    tokenized = payload.get("tokenized_corpus") or []
    if len(bm25_ids) != len(tokenized):
        errors.append(
            f"BM25 corpus length mismatch: chunk_ids={len(bm25_ids)} "
            f"tokenized_corpus={len(tokenized)}"
        )
    expected = list(chunk_ids)
    if bm25_ids != expected:
        only_bm25 = sorted(set(bm25_ids) - set(expected))
        only_chunks = sorted(set(expected) - set(bm25_ids))
        errors.append(
            "BM25 corpus chunk_ids out of sync with chunks.jsonl "
            f"(only_bm25={len(only_bm25)}, only_chunks={len(only_chunks)})."
        )
    return errors


def verify_chroma(
    settings=None,
    *,
    expected_chunk_ids: Optional[Sequence[str]] = None,
) -> List[str]:
    settings = settings or get_settings()
    errors: List[str] = []
    try:
        _, collection = get_or_create_collection(settings, reset=False)
        assert_collection_compatible(collection, settings)
        count = collection.count()
        if count <= 0:
            errors.append("Chroma collection is empty.")
        meta = dict(collection.metadata or {})
        if str(meta.get("embedding_model")) != settings.embedding_model:
            errors.append(f"Chroma embedding_model mismatch: {meta.get('embedding_model')}")
        if str(meta.get("embedding_dimension")) != str(EMBEDDING_DIMENSION):
            errors.append(
                f"Chroma embedding_dimension mismatch: {meta.get('embedding_dimension')}"
            )
        if str(meta.get("hnsw:space")) != settings.chroma_distance_metric:
            errors.append(f"Chroma hnsw:space mismatch: {meta.get('hnsw:space')}")

        if expected_chunk_ids is not None:
            chroma_ids = set(collection.get(include=[])["ids"])
            expected = set(expected_chunk_ids)
            if count != len(expected):
                errors.append(
                    f"Chroma count {count} != chunks.jsonl count {len(expected)}."
                )
            only_chroma = sorted(chroma_ids - expected)
            only_chunks = sorted(expected - chroma_ids)
            if only_chroma or only_chunks:
                errors.append(
                    "Chroma chunk_ids out of sync with chunks.jsonl "
                    f"(only_chroma={len(only_chroma)}, only_chunks={len(only_chunks)})."
                )
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Chroma verification failed: {exc}")
    return errors


def write_report(
    path: Path,
    chunks: Sequence[CorpusChunk],
    errors: Sequence[str],
) -> None:
    by_type = Counter(c.doc_type for c in chunks)
    by_fact = Counter(c.fact_category for c in chunks)
    word_lens = [len(c.embed_text.split()) for c in chunks]
    report = {
        "total_chunks": len(chunks),
        "by_doc_type": dict(by_type),
        "by_fact_category": dict(by_fact),
        "token_proxy_words": {
            "min": min(word_lens) if word_lens else 0,
            "avg": round(sum(word_lens) / len(word_lens), 2) if word_lens else 0,
            "max": max(word_lens) if word_lens else 0,
        },
        "needs_review_chunk_ids": [c.chunk_id for c in chunks if c.needs_review],
        "verify_errors": list(errors),
        "ok": len(errors) == 0,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Verify hybrid FAQ corpus integrity.")
    parser.add_argument("--chunks", type=Path, default=settings.processed_chunks_path)
    parser.add_argument("--manifest", type=Path, default=settings.sources_manifest_path)
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "chunk_report.json",
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Skip BGE token-length checks (faster CI without model download).",
    )
    parser.add_argument(
        "--skip-chroma",
        action="store_true",
        help="Skip ChromaDB collection metadata checks.",
    )
    parser.add_argument(
        "--normalized",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "normalized_schemes.json",
        help="Path to normalized_schemes.json (Phase 7 nav/aum checks).",
    )
    parser.add_argument(
        "--skip-normalized",
        action="store_true",
        help="Skip normalized_schemes.json volatile-field checks.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    settings = get_settings()

    if not args.chunks.exists():
        logger.error("Missing chunks file: %s", args.chunks)
        return 1

    manifest = load_sources_manifest(args.manifest)
    scheme_slugs = [s.scheme_slug for s in manifest.schemes]
    ok_urls = _ok_snapshot_urls(args.raw_dir)
    chunks = load_chunks_jsonl(args.chunks)

    embeddings = None if args.skip_embeddings else EmbeddingService(settings)
    errors = verify_chunks(
        chunks,
        scheme_slugs=scheme_slugs,
        ok_urls=ok_urls,
        embeddings=embeddings,
    )

    if not args.skip_normalized:
        errors.extend(verify_normalized_volatile(args.normalized, scheme_slugs))

    chunk_ids = [c.chunk_id for c in chunks]
    bm25_path = args.chunks.parent / BM25_CORPUS_FILENAME
    errors.extend(verify_bm25_corpus(bm25_path, chunk_ids))

    if not args.skip_chroma:
        errors.extend(verify_chroma(settings, expected_chunk_ids=chunk_ids))

    write_report(args.report, chunks, errors)

    if errors:
        for err in errors:
            logger.error("FAIL: %s", err)
        logger.error("verify_corpus failed with %d error(s). Report: %s", len(errors), args.report)
        return 1

    logger.info(
        "verify_corpus OK: %d chunks, 10/10 schemes, Chroma=%s, model=%s",
        len(chunks),
        settings.chroma_collection_name,
        settings.embedding_model,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
