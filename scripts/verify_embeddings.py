"""Smoke-check that BGE embeddings retrieve the right corpus chunks.

Shows:
  1. Sample document + query vectors (dimension, L2 norm, first dims)
  2. Cosine similarity: matching query vs unrelated query
  3. Live Chroma dense search for FAQ questions with PASS/FAIL checks

Usage:
  python scripts/verify_embeddings.py
  python scripts/verify_embeddings.py --top-k 5
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import (  # noqa: E402
    BGE_QUERY_INSTRUCTION_PREFIX,
    EMBEDDING_DIMENSION,
    get_settings,
)
from backend.app.rag.embeddings import EmbeddingService  # noqa: E402
from backend.app.rag.indexing import (  # noqa: E402
    assert_collection_compatible,
    get_or_create_collection,
    load_chunks_jsonl,
)


@dataclass(frozen=True)
class Probe:
    question: str
    scheme_slug: str
    expect_fact_category: str
    expect_text_substr: str


PROBES: Tuple[Probe, ...] = (
    Probe(
        question="What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
        scheme_slug="hdfc-mid-cap-fund-direct-growth",
        expect_fact_category="expense_ratio",
        expect_text_substr="0.73%",
    ),
    Probe(
        question="What is the exit load for HDFC Mid Cap Fund Direct Growth?",
        scheme_slug="hdfc-mid-cap-fund-direct-growth",
        expect_fact_category="exit_load",
        expect_text_substr="1%",
    ),
    Probe(
        question="What is the minimum SIP for Quantum Small Cap Fund Direct Growth?",
        scheme_slug="quantum-small-cap-fund-direct-growth",
        expect_fact_category="min_sip",
        expect_text_substr="₹500",
    ),
    Probe(
        question="What is the lock-in period for Quantum ELSS Tax Saver Fund Direct Growth?",
        scheme_slug="quantum-elss-tax-saver-fund-direct-growth",
        expect_fact_category="lock_in_period",
        expect_text_substr="3 year",
    ),
    Probe(
        question="What is the riskometer of HDFC Large Cap Fund Direct Growth?",
        scheme_slug="hdfc-large-cap-fund-direct-growth",
        expect_fact_category="riskometer",
        expect_text_substr="Very High",
    ),
    Probe(
        question="What is the benchmark of Quantum Flexi Cap Fund Direct Growth?",
        scheme_slug="quantum-flexi-cap-fund-direct-growth",
        expect_fact_category="benchmark_index",
        expect_text_substr="BSE 500",
    ),
)


def _l2_norm(vec: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vector length mismatch")
    # Vectors from the service are L2-normalized; still compute explicitly.
    denom = _l2_norm(a) * _l2_norm(b)
    if denom == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / denom


def _fmt_vec(vec: Sequence[float], *, preview: int = 8) -> str:
    head = ", ".join(f"{v:.4f}" for v in vec[:preview])
    return f"dim={len(vec)}  L2={_l2_norm(vec):.4f}  first_{preview}=[{head}, ...]"


def _section(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def show_sample_embeddings(service: EmbeddingService) -> None:
    _section("1) Sample embeddings (document vs query encoding)")

    doc_text = (
        "The expense ratio (Direct Plan TER) of HDFC Mid Cap Fund Direct Growth "
        "(Direct - Growth plan) is 0.73%."
    )
    related_q = "What is the TER / expense ratio of HDFC Mid Cap Fund?"
    unrelated_q = "How do I download my mutual fund capital gains statement?"

    print(f"Model          : {service.model_name}")
    print(f"Expected dim   : {EMBEDDING_DIMENSION}")
    print(f"Query prefix   : {BGE_QUERY_INSTRUCTION_PREFIX!r}")
    print()
    print(f"Document text  : {doc_text}")
    doc_vec = service.embed_documents([doc_text])[0]
    print(f"Document vector: {_fmt_vec(doc_vec)}")
    print()
    print(f"Related query  : {related_q}")
    rel_vec = service.embed_query(related_q)
    print(f"Query vector   : {_fmt_vec(rel_vec)}")
    print()
    print(f"Unrelated query: {unrelated_q}")
    unr_vec = service.embed_query(unrelated_q)
    print(f"Query vector   : {_fmt_vec(unr_vec)}")
    print()

    sim_related = _cosine(doc_vec, rel_vec)
    sim_unrelated = _cosine(doc_vec, unr_vec)
    print(f"Cosine(doc, related query)   = {sim_related:.4f}")
    print(f"Cosine(doc, unrelated query) = {sim_unrelated:.4f}")

    if len(doc_vec) != EMBEDDING_DIMENSION:
        raise SystemExit(f"FAIL: document embedding dim {len(doc_vec)} != {EMBEDDING_DIMENSION}")
    if abs(_l2_norm(doc_vec) - 1.0) > 0.05:
        raise SystemExit(f"FAIL: document embedding not ~unit length (L2={_l2_norm(doc_vec):.4f})")
    if sim_related <= sim_unrelated:
        raise SystemExit(
            "FAIL: related query is not closer to the expense-ratio card than the unrelated query"
        )
    print("CHECK: related query is closer than unrelated query  -> PASS")


def dense_search(
    collection,
    service: EmbeddingService,
    question: str,
    *,
    top_k: int,
    scheme_slug: Optional[str],
) -> List[dict]:
    vector = service.embed_query(question)
    kwargs = {
        "query_embeddings": [vector],
        "n_results": top_k,
        "include": ["documents", "metadatas", "distances"],
    }
    if scheme_slug:
        kwargs["where"] = {
            "$or": [
                {"scheme_slug": scheme_slug},
                {"scheme_slug": "*"},
            ]
        }
        kwargs["n_results"] = min(top_k * 2, 12)

    raw = collection.query(**kwargs)
    ids = (raw.get("ids") or [[]])[0]
    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    dists = (raw.get("distances") or [[]])[0]

    hits: List[dict] = []
    for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
        meta = meta or {}
        if scheme_slug and meta.get("scheme_slug") not in {scheme_slug, "*"}:
            continue
        hits.append(
            {
                "chunk_id": chunk_id,
                "text": doc or "",
                "distance": float(dist) if dist is not None else None,
                "similarity": (1.0 - float(dist)) if dist is not None else None,
                "scheme_slug": meta.get("scheme_slug", ""),
                "fact_category": meta.get("fact_category", ""),
                "doc_type": meta.get("doc_type", ""),
            }
        )
        if len(hits) >= top_k:
            break
    return hits


def run_probe_queries(
    collection,
    service: EmbeddingService,
    *,
    top_k: int,
) -> int:
    _section("2) Dense retrieval probes (question -> top chunks)")
    failures = 0

    for i, probe in enumerate(PROBES, start=1):
        print()
        print(f"--- Probe {i}/{len(PROBES)} ---")
        print(f"Q: {probe.question}")
        print(f"Filter scheme_slug={probe.scheme_slug}")
        print(f"Expect fact_category={probe.expect_fact_category!r}, text contains {probe.expect_text_substr!r}")

        hits = dense_search(
            collection,
            service,
            probe.question,
            top_k=top_k,
            scheme_slug=probe.scheme_slug,
        )
        if not hits:
            print("RESULT: no hits")
            print("STATUS: FAIL")
            failures += 1
            continue

        for rank, hit in enumerate(hits, start=1):
            sim = hit["similarity"]
            sim_s = f"{sim:.4f}" if sim is not None else "n/a"
            text_preview = (hit["text"] or "").replace("\n", " ")[:110]
            print(
                f"  #{rank} sim={sim_s}  fact={hit['fact_category'] or '-'}  "
                f"slug={hit['scheme_slug']}  {text_preview}"
            )

        top = hits[0]
        category_ok = top["fact_category"] == probe.expect_fact_category or any(
            h["fact_category"] == probe.expect_fact_category for h in hits[:3]
        )
        text_ok = any(
            probe.expect_text_substr.lower() in (h["text"] or "").lower() for h in hits[:3]
        )
        scheme_ok = all(
            h["scheme_slug"] in {probe.scheme_slug, "*"} for h in hits
        )

        ok = category_ok and text_ok and scheme_ok
        print(
            f"STATUS: {'PASS' if ok else 'FAIL'}  "
            f"(category_ok={category_ok}, text_ok={text_ok}, scheme_ok={scheme_ok})"
        )
        if not ok:
            failures += 1

    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify embedding quality against Chroma corpus")
    parser.add_argument("--top-k", type=int, default=3, help="Dense hits to show per question")
    args = parser.parse_args()

    settings = get_settings()
    print("Embedding verification")
    print(f"  embedding_model : {settings.embedding_model}")
    print(f"  chroma_dir      : {settings.chroma_persist_dir}")
    print(f"  collection      : {settings.chroma_collection_name}")
    print(f"  chunks          : {settings.processed_chunks_path}")

    chunks = load_chunks_jsonl(Path(settings.processed_chunks_path))
    print(f"  loaded chunks   : {len(chunks)}")

    service = EmbeddingService(settings)
    show_sample_embeddings(service)

    _, collection = get_or_create_collection(settings)
    assert_collection_compatible(collection, settings)
    print()
    print(f"Chroma count     : {collection.count()}")
    print(f"Chroma metadata  : {dict(collection.metadata or {})}")

    failures = run_probe_queries(collection, service, top_k=args.top_k)

    _section("Summary")
    total = len(PROBES)
    passed = total - failures
    print(f"Probes passed: {passed}/{total}")
    if failures:
        print("Overall: FAIL — embeddings or index may be mismatched / stale")
        return 1
    print("Overall: PASS — dense embeddings match expected FAQ facts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
