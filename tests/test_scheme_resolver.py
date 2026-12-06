"""Unit tests for Phase 3 Task 1: scheme entity & co-reference resolver."""

from __future__ import annotations

import re

import pytest

from backend.app.config import MAX_RESPONSE_SENTENCES, is_url_allowed
from backend.app.guardrails.output_validator import count_sentences
from backend.app.guardrails.refusal_templates import last_updated_footer, render_template
from backend.app.rag.scheme_resolver import (
    build_clarification,
    find_scheme_matches,
    looks_like_coreference,
    resolve_scheme,
    rewrite_query_with_scheme,
)
from backend.app.manifest_schema import load_sources_manifest
from backend.app.config import get_settings

_FOOTER_RE = re.compile(r"^Last updated from sources: \d{4}-\d{2}-\d{2}$")
_URL_RE = re.compile(r"https?://[^\s)]+")

_HDFC_MID = "hdfc-mid-cap-fund-direct-growth"
_HDFC_MULTI = "hdfc-multi-cap-fund-direct-growth"
_HDFC_SMALL = "hdfc-small-cap-fund-direct-growth"
_QUANTUM_SMALL = "quantum-small-cap-fund-direct-growth"
_QUANTUM_ELSS = "quantum-elss-tax-saver-fund-direct-growth"
_QUANTUM_FLEXI = "quantum-flexi-cap-fund-direct-growth"
_HDFC_SILVER = "hdfc-silver-etf-fof-direct-growth"


def _manifest():
    return load_sources_manifest(get_settings().sources_manifest_path)


def _scheme(slug: str):
    for scheme in _manifest().schemes:
        if scheme.scheme_slug == slug:
            return scheme
    raise AssertionError(f"missing scheme {slug}")


def _assert_clarification_contract(response) -> None:
    assert response.response_type == "clarification"
    assert 1 <= count_sentences(response.body) <= MAX_RESPONSE_SENTENCES
    assert not _URL_RE.search(response.body)
    assert is_url_allowed(response.citation_url)
    rendered = render_template(response)
    assert _URL_RE.findall(rendered) == [response.citation_url]
    footer = rendered.strip().splitlines()[-1]
    assert _FOOTER_RE.match(footer)
    assert footer == last_updated_footer(response.last_updated)


# ---------------------------------------------------------------------------
# Named-scheme resolution (including confusable pairs)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query,expected_slug",
    [
        ("What is the expense ratio of HDFC Mid Cap Fund Direct Growth?", _HDFC_MID),
        ("hdfc mid cap exit load", _HDFC_MID),
        ("HDFC Mid-Cap TER", _HDFC_MID),
        ("expense ratio of HDFC Multi Cap Fund", _HDFC_MULTI),
        ("hdfc multicap minimum sip", _HDFC_MULTI),
        ("HDFC Small Cap Fund riskometer", _HDFC_SMALL),
        ("Quantum Small Cap Fund Direct Growth lock-in", _QUANTUM_SMALL),
        ("quantum small-cap exit load", _QUANTUM_SMALL),
        ("What is the lock-in for Quantum ELSS Tax Saver?", _QUANTUM_ELSS),
        ("quantum tax saver benchmark", _QUANTUM_ELSS),
        ("quantum elss lock in period", _QUANTUM_ELSS),
        ("HDFC Silver FoF expense ratio", _HDFC_SILVER),
        ("quantum flexi cap TER", _QUANTUM_FLEXI),
    ],
)
def test_resolves_named_schemes(query: str, expected_slug: str) -> None:
    result = resolve_scheme(query)
    assert result.status == "resolved"
    assert result.scheme_slug == expected_slug
    assert result.amc is not None
    assert result.scheme_name is not None


def test_distinguishes_hdfc_mid_vs_multi() -> None:
    mid = resolve_scheme("What is the benchmark of HDFC Mid Cap?")
    multi = resolve_scheme("What is the benchmark of HDFC Multi Cap?")
    assert mid.status == "resolved"
    assert multi.status == "resolved"
    assert mid.scheme_slug == _HDFC_MID
    assert multi.scheme_slug == _HDFC_MULTI
    assert mid.scheme_slug != multi.scheme_slug


def test_distinguishes_hdfc_vs_quantum_small_cap() -> None:
    hdfc = resolve_scheme("HDFC Small Cap Fund Direct Growth expense ratio")
    quantum = resolve_scheme("Quantum Small Cap Fund Direct Growth expense ratio")
    assert hdfc.scheme_slug == _HDFC_SMALL
    assert quantum.scheme_slug == _QUANTUM_SMALL


def test_alias_ranking_prefers_longer_match() -> None:
    matches = find_scheme_matches("hdfc mid cap opportunities")
    assert matches[0].scheme_slug == _HDFC_MID


# ---------------------------------------------------------------------------
# Ambiguity → clarification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "What is the expense ratio of Small Cap Fund?",
        "small cap fund exit load",
        "Tell me about the Small Cap Fund",
        "smallcap riskometer",
    ],
)
def test_ambiguous_small_cap_without_amc_or_active(query: str) -> None:
    result = resolve_scheme(query)
    assert result.status == "ambiguous"
    assert result.clarification is not None
    _assert_clarification_contract(result.clarification)
    slugs = {m.scheme_slug for m in result.candidates}
    assert _HDFC_SMALL in slugs
    assert _QUANTUM_SMALL in slugs
    body = result.clarification.body.lower()
    assert "hdfc" in body or "quantum" in body


def test_ambiguous_small_cap_uses_active_scheme() -> None:
    result = resolve_scheme(
        "What about the Small Cap Fund exit load?",
        active_scheme_slug=_QUANTUM_SMALL,
    )
    assert result.status == "coref"
    assert result.scheme_slug == _QUANTUM_SMALL
    assert "Quantum Small Cap Fund Direct Growth" in result.rewritten_query


def test_build_clarification_mentions_candidates() -> None:
    matches = find_scheme_matches("small cap fund")
    response = build_clarification(matches[:2])
    _assert_clarification_contract(response)
    assert "HDFC Small Cap" in response.body or "Quantum Small Cap" in response.body


# ---------------------------------------------------------------------------
# Co-reference rewriting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "What is its exit load?",
        "And what is its benchmark?",
        "And benchmark?",
        "its riskometer?",
        "What about the lock-in period?",
        "exit load?",
    ],
)
def test_coreference_injects_active_scheme(query: str) -> None:
    active = _scheme(_HDFC_MID)
    result = resolve_scheme(query, active_scheme_slug=active.scheme_slug)
    assert result.status == "coref"
    assert result.scheme_slug == _HDFC_MID
    assert active.scheme_name in result.rewritten_query
    assert looks_like_coreference(query)


def test_coreference_without_active_scheme_stays_unresolved_or_ambiguous() -> None:
    result = resolve_scheme("What is its exit load?")
    assert result.status in {"none", "ambiguous"}
    assert result.scheme_slug is None


def test_rewrite_query_with_scheme_pronoun() -> None:
    scheme = _scheme(_QUANTUM_ELSS)
    rewritten = rewrite_query_with_scheme("What is its exit load?", scheme)
    assert scheme.scheme_name in rewritten
    assert "exit load" in rewritten.lower()


def test_rewrite_standalone_attribute() -> None:
    scheme = _scheme(_HDFC_MID)
    rewritten = rewrite_query_with_scheme("And benchmark?", scheme)
    assert scheme.scheme_name in rewritten
    assert "benchmark" in rewritten.lower()


def test_named_scheme_overrides_active_scheme() -> None:
    result = resolve_scheme(
        "What is the TER of Quantum Flexi Cap Fund?",
        active_scheme_slug=_HDFC_MID,
    )
    assert result.status == "resolved"
    assert result.scheme_slug == _QUANTUM_FLEXI


def test_thread_isolation_style_followups() -> None:
    """Mirrors Phase 4 isolation scenario at the resolver layer."""
    thread_a = resolve_scheme(
        "What is its exit load?",
        active_scheme_slug=_HDFC_MID,
    )
    thread_b = resolve_scheme(
        "What is its lock-in period?",
        active_scheme_slug=_QUANTUM_ELSS,
    )
    assert thread_a.scheme_slug == _HDFC_MID
    assert thread_b.scheme_slug == _QUANTUM_ELSS
    assert "HDFC Mid Cap" in thread_a.rewritten_query
    assert "Quantum ELSS" in thread_b.rewritten_query


# ---------------------------------------------------------------------------
# Non-scheme / procedural queries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "How do I download my mutual fund capital gains statement?",
        "How can I get my CAS from MF Central?",
        "What is a riskometer?",
    ],
)
def test_procedural_queries_have_no_scheme(query: str) -> None:
    result = resolve_scheme(query)
    assert result.status == "none"
    assert result.scheme_slug is None
    assert result.clarification is None


def test_empty_query() -> None:
    result = resolve_scheme("   ")
    assert result.status == "none"
    assert result.reason == "empty_query"
