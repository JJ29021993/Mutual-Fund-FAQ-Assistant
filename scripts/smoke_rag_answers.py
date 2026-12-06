"""Phase 3 smoke: grounded answers for the seven required FAQ categories.

Runs scheme resolution -> hybrid retrieval -> grounded generation, then asserts
the output contract (<=3 sentences, one allowlisted citation, last-updated
footer). Uses the configured LLM provider (default Groq).

Usage (from repo root, with GROQ_API_KEY set or present in .env / docs/.env):

    python scripts/smoke_rag_answers.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    load_dotenv(ROOT / "docs" / ".env", override=False)
except ImportError:
    pass

from backend.app.config import MAX_RESPONSE_SENTENCES, get_settings, is_url_allowed
from backend.app.guardrails.output_validator import count_sentences, render_validated
from backend.app.rag.generator import generate_grounded_answer, get_grounded_generator
from backend.app.rag.hybrid_retriever import get_hybrid_retriever
from backend.app.rag.scheme_resolver import resolve_scheme

# Clear settings cache so dotenv-loaded keys are visible.
get_settings.cache_clear()
get_grounded_generator.cache_clear()

SmokeCase = Tuple[str, str, Optional[str]]

CASES: List[SmokeCase] = [
    (
        "expense_ratio",
        "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
        "hdfc-mid-cap-fund-direct-growth",
    ),
    (
        "exit_load",
        "What is the exit load of HDFC Mid Cap Fund Direct Growth?",
        "hdfc-mid-cap-fund-direct-growth",
    ),
    (
        "min_sip",
        "What is the minimum SIP amount for HDFC Mid Cap Fund Direct Growth?",
        "hdfc-mid-cap-fund-direct-growth",
    ),
    (
        "elss_lock_in",
        "What is the lock-in period for Quantum ELSS Tax Saver Fund Direct Growth?",
        "quantum-elss-tax-saver-fund-direct-growth",
    ),
    (
        "riskometer",
        "What is the riskometer of Quantum Small Cap Fund Direct Growth?",
        "quantum-small-cap-fund-direct-growth",
    ),
    (
        "benchmark",
        "What is the benchmark index of HDFC Mid Cap Fund Direct Growth?",
        "hdfc-mid-cap-fund-direct-growth",
    ),
    (
        "capital_gains",
        "How do I download my mutual fund capital gains statement?",
        None,
    ),
]


def _run_case(label: str, query: str, expected_slug: Optional[str]) -> None:
    resolution = resolve_scheme(query, active_scheme_slug=None)
    if resolution.clarification is not None:
        raise AssertionError(f"{label}: unexpected clarification for {query!r}")
    slug = resolution.scheme_slug or expected_slug
    rewritten = resolution.rewritten_query or query
    retrieval = get_hybrid_retriever().retrieve(rewritten, scheme_slug=slug)
    if expected_slug and slug != expected_slug:
        raise AssertionError(f"{label}: resolved {slug!r}, expected {expected_slug!r}")
    if not retrieval.chunks:
        raise AssertionError(f"{label}: no chunks retrieved ({retrieval.reason})")

    result = generate_grounded_answer(query, retrieval)
    response = result.response
    if response.response_type != "answer":
        raise AssertionError(
            f"{label}: expected answer, got {response.response_type} ({result.reason})"
        )
    sentences = count_sentences(response.body)
    if not (1 <= sentences <= MAX_RESPONSE_SENTENCES):
        raise AssertionError(f"{label}: sentence_count={sentences}")
    if not is_url_allowed(response.citation_url):
        raise AssertionError(f"{label}: citation not allowlisted")
    rendered = render_validated(response)
    if "Last updated from sources:" not in rendered:
        raise AssertionError(f"{label}: missing last-updated footer")

    print(f"PASS  [{label}]")
    print(f"  body: {response.body}")
    print(f"  source: {response.citation_url}")
    print(f"  footer: Last updated from sources: {response.last_updated}")
    print(f"  llm={result.used_llm} reason={result.reason}")
    print()


def main() -> int:
    settings = get_settings()
    if settings.llm_provider == "groq" and not settings.groq_api_key.strip():
        print("FAIL  GROQ_API_KEY is not set", file=sys.stderr)
        return 1

    print(
        f"Provider={settings.llm_provider} model={settings.llm_model} "
        f"temp=0.0 cases={len(CASES)}"
    )
    print()

    failures = 0
    for label, query, expected_slug in CASES:
        try:
            _run_case(label, query, expected_slug)
        except Exception as exc:  # noqa: BLE001 — smoke reports each case
            failures += 1
            print(f"FAIL  [{label}] {exc}", file=sys.stderr)
            print()

    if failures:
        print(f"{failures}/{len(CASES)} cases failed", file=sys.stderr)
        return 1
    print(f"OK  {len(CASES)}/{len(CASES)} grounded FAQ categories passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
