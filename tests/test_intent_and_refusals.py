"""Unit tests for Stage 2 intent routing and deterministic refusal templates."""

from __future__ import annotations

import re
from typing import Optional
from urllib.parse import urlparse

import pytest

from backend.app.config import MAX_RESPONSE_SENTENCES, get_settings, is_url_allowed
from backend.app.guardrails.intent_router import (
    CLASSIFIER_TEMPERATURE,
    Intent,
    LLMIntentClassifier,
    classify_intent,
    parse_intent_label,
)
from backend.app.guardrails.refusal_templates import (
    AMFI_NAV_PERFORMANCE_URL,
    advisory_refusal,
    factsheet_redirect,
    last_updated_footer,
    out_of_scope_notice,
    render_template,
    template_for_intent,
)
from backend.app.manifest_schema import load_sources_manifest
from backend.app.schemas import ValidatedResponse

_FOOTER_RE = re.compile(r"^Last updated from sources: \d{4}-\d{2}-\d{2}$")
_URL_RE = re.compile(r"https?://[^\s)]+")


def _manifest():
    return load_sources_manifest(get_settings().sources_manifest_path)


def _sentence_count(body: str) -> int:
    return len(re.findall(r"[^.!?]+[.!?]", body.strip()))


def _assert_contract(response: ValidatedResponse, *, response_type: str) -> None:
    assert response.response_type == response_type
    assert 1 <= _sentence_count(response.body) <= MAX_RESPONSE_SENTENCES
    assert _sentence_count(response.body) == 2
    assert not _URL_RE.search(response.body)
    assert is_url_allowed(response.citation_url)
    rendered = render_template(response)
    assert _URL_RE.findall(rendered) == [response.citation_url]
    footer = rendered.strip().splitlines()[-1]
    assert _FOOTER_RE.match(footer)
    assert footer == last_updated_footer(response.last_updated)
    assert response.last_updated == _manifest().last_reviewed


def _llm_must_not_run(_query: str) -> Optional[Intent]:
    raise AssertionError("Tier B LLM was called for a Tier A query")


@pytest.mark.parametrize(
    "query",
    [
        "Should I invest in HDFC Small Cap?",
        "should i buy Quantum ELSS?",
        "Which fund is better, HDFC Mid Cap or Quantum Flexi Cap?",
        "Which is better: HDFC Large Cap or Multi Cap?",
        "What is the best mutual fund?",
        "What is the best ELSS?",
        "Can you recommend a scheme?",
        "Is it a good time to buy?",
        "Is Quantum Flexi Cap worth investing?",
    ],
)
def test_tier_a_advisory_cues(query: str) -> None:
    result = classify_intent(query, llm=_llm_must_not_run)
    assert result.intent is Intent.ADVISORY_OR_OPINION
    assert result.tier == "rules"
    assert result.reason == "advisory_cue"


@pytest.mark.parametrize(
    "query",
    [
        "What is the 1 year return of HDFC Mid Cap?",
        "Show the 5-year return of Quantum Small Cap",
        "What is the 3y CAGR of HDFC Large Cap?",
        "What is the XIRR if I invested monthly?",
        "Calculate SIP return for Rs 5000",
        "What is the past performance of Quantum ELSS?",
        "Compare returns of HDFC Mid Cap and Quantum Flexi Cap",
    ],
)
def test_tier_a_performance_queries(query: str) -> None:
    result = classify_intent(query, llm=_llm_must_not_run)
    assert result.intent is Intent.PERFORMANCE_RETURNS
    assert result.tier == "rules"
    assert result.reason == "performance_cue"


@pytest.mark.parametrize(
    "query",
    [
        "What is the NAV for HDFC Mid Cap Fund direct growth?",
        "What is the net asset value of Quantum Small Cap?",
        "Show today's NAV of HDFC Large Cap Fund",
    ],
)
def test_tier_a_nav_queries_are_factual(query: str) -> None:
    """Phase 7: NAV is an indexed volatile fact, not a performance redirect."""
    result = classify_intent(query, llm=_llm_must_not_run)
    assert result.intent is Intent.FACTUAL_SCHEME
    assert result.tier == "rules"
    assert result.reason == "factual_cue"


@pytest.mark.parametrize(
    "query",
    [
        "What is the NAV of SBI Bluechip Fund?",
        "What is the expense ratio of ICICI Prudential Bluechip?",
        "Tell me about Axis Bluechip Fund",
        "Nippon India Small Cap exit load",
        "Should I invest in Parag Parikh Flexi Cap?",
    ],
)
def test_tier_a_competitor_amcs_are_out_of_scope(query: str) -> None:
    result = classify_intent(query, llm=_llm_must_not_run)
    assert result.intent is Intent.OUT_OF_SCOPE
    assert result.tier == "rules"
    assert result.reason == "competitor_amc"


@pytest.mark.parametrize(
    "query",
    [
        "What is the expense ratio of HDFC Mid Cap Fund?",
        "What is the lock-in period for Quantum ELSS?",
        "What is the exit load of Quantum Small Cap Fund Direct Growth?",
        "What is the minimum SIP for HDFC Large Cap?",
        "SEBI riskometer of HDFC Multi Cap",
        "What is the benchmark index of HDFC Mid Cap Fund?",
        "Is the benchmark a Total Return Index?",
        "Tell me about Quantum Flexi Cap Fund Direct Growth",
        "HDFC Mid Cap has a 3 year lock-in? No, only ELSS does.",
        "What is the capital gains tax impact of Quantum ELSS?",
    ],
)
def test_tier_a_factual_scheme_queries(query: str) -> None:
    result = classify_intent(query, llm=_llm_must_not_run)
    assert result.intent is Intent.FACTUAL_SCHEME
    assert result.tier == "rules"
    assert result.reason == "factual_cue"


@pytest.mark.parametrize(
    "query",
    [
        "How do I download my capital gains report?",
        "How can I download my mutual fund statement?",
        "Where do I get my CAS?",
        "How do I download the consolidated account statement?",
        "How do I redeem units from my folio?",
    ],
)
def test_tier_a_procedural_queries(query: str) -> None:
    result = classify_intent(query, llm=_llm_must_not_run)
    assert result.intent is Intent.PROCEDURAL_OPS
    assert result.tier == "rules"
    assert result.reason == "procedural_cue"


def test_nuanced_suitability_uses_tier_b_llm() -> None:
    query = "I have ₹50,000 for 2 years, will Quantum Small Cap suit my goal?"
    calls: list[str] = []

    def fake_llm(text: str) -> Intent:
        calls.append(text)
        return Intent.ADVISORY_OR_OPINION

    result = classify_intent(query, llm=fake_llm)
    assert result.intent is Intent.ADVISORY_OR_OPINION
    assert result.tier == "llm"
    assert result.reason == "llm"
    assert calls == [query]


def test_llm_classifier_requests_temperature_zero() -> None:
    seen: dict[str, float] = {}

    def complete(query: str, temperature: float) -> str:
        seen["temperature"] = temperature
        assert "suit" in query.lower()
        return '{"intent": "ADVISORY_OR_OPINION"}'

    predicted = LLMIntentClassifier(complete=complete).classify(
        "Will Quantum Small Cap suit my goal?"
    )
    assert predicted is Intent.ADVISORY_OR_OPINION
    assert seen["temperature"] == CLASSIFIER_TEMPERATURE == 0.0


def test_invalid_llm_output_falls_back_for_goal_phrasing() -> None:
    result = classify_intent(
        "I have ₹50,000 for 2 years, will Quantum Small Cap suit my goal?",
        llm=lambda _query: None,
    )
    assert result.intent is Intent.ADVISORY_OR_OPINION
    assert result.tier == "fallback"
    assert result.reason == "fallback_advisory"


def test_stocks_query_falls_back_out_of_scope_without_llm() -> None:
    result = classify_intent("Tell me about stocks to buy.", allow_llm=False)
    assert result.intent is Intent.OUT_OF_SCOPE
    assert result.tier == "fallback"


def test_empty_query_is_out_of_scope() -> None:
    result = classify_intent("   ", llm=_llm_must_not_run)
    assert result.intent is Intent.OUT_OF_SCOPE
    assert result.tier == "fallback"
    assert result.reason == "empty_query"


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"intent": "FACTUAL_SCHEME"}', Intent.FACTUAL_SCHEME),
        ('```json\n{"intent": "OUT_OF_SCOPE"}\n```', Intent.OUT_OF_SCOPE),
        ("PROCEDURAL_OPS", Intent.PROCEDURAL_OPS),
        ('{"intent": "NOT_A_LABEL"}', None),
        ("", None),
    ],
)
def test_parse_intent_label(raw: str, expected: Optional[Intent]) -> None:
    assert parse_intent_label(raw) is expected


def test_advisory_beats_performance_when_both_cues_exist() -> None:
    result = classify_intent(
        "Which fund is better based on 1 year return, HDFC or Quantum?",
        llm=_llm_must_not_run,
    )
    assert result.intent is Intent.ADVISORY_OR_OPINION
    assert result.tier == "rules"


def test_advisory_refusal_uses_amfi_education_link() -> None:
    response = advisory_refusal()
    _assert_contract(response, response_type="refusal")
    education = next(
        doc
        for doc in _manifest().procedural_and_regulatory_sources
        if doc.use_for_refusal_education and doc.authority == "AMFI"
    )
    assert response.citation_url == str(education.source_url)
    assert urlparse(response.citation_url).hostname == "www.amfiindia.com"
    body = response.body.lower()
    assert "facts-only" in body
    assert "cannot offer investment advice" in body
    assert "scheme comparisons" in body
    assert "you should" not in body
    assert "recommend" not in body


def test_advisory_refusal_can_cite_sebi() -> None:
    response = advisory_refusal(education="SEBI")
    _assert_contract(response, response_type="refusal")
    assert urlparse(response.citation_url).hostname == "investor.sebi.gov.in"


@pytest.mark.parametrize(
    "scheme_slug,host",
    [
        ("hdfc-mid-cap-fund-direct-growth", "www.hdfcfund.com"),
        ("hdfc-small-cap-fund-direct-growth", "www.hdfcfund.com"),
        ("quantum-elss-tax-saver-fund-direct-growth", "www.quantumamc.com"),
        ("quantum-flexi-cap-fund-direct-growth", "www.quantumamc.com"),
    ],
)
def test_factsheet_redirect_uses_scheme_factsheet(scheme_slug: str, host: str) -> None:
    response = factsheet_redirect(scheme_slug=scheme_slug)
    _assert_contract(response, response_type="factsheet_redirect")
    scheme = next(item for item in _manifest().schemes if item.scheme_slug == scheme_slug)
    assert response.citation_url == str(scheme.factsheet_url)
    assert urlparse(response.citation_url).hostname == host
    assert "groww.in" not in response.citation_url
    body = response.body.lower()
    assert "does not compute returns" in body
    assert "compare performance" in body


@pytest.mark.parametrize(
    "amc,host",
    [
        ("HDFC Mutual Fund", "www.hdfcfund.com"),
        ("hdfc", "www.hdfcfund.com"),
        ("Quantum Mutual Fund", "www.quantumamc.com"),
        ("quantum", "www.quantumamc.com"),
    ],
)
def test_factsheet_redirect_uses_amc_when_scheme_is_absent(amc: str, host: str) -> None:
    response = factsheet_redirect(amc=amc)
    _assert_contract(response, response_type="factsheet_redirect")
    assert urlparse(response.citation_url).hostname == host


def test_factsheet_redirect_without_scheme_uses_amfi_portal() -> None:
    response = factsheet_redirect()
    _assert_contract(response, response_type="factsheet_redirect")
    assert response.citation_url == AMFI_NAV_PERFORMANCE_URL
    assert urlparse(response.citation_url).hostname == "www.amfiindia.com"
    assert "factsheet" not in response.citation_url
    assert "groww.in" not in response.citation_url
    assert "amfi portal" in response.body.lower()


def test_unknown_scheme_slug_falls_back_to_amfi_portal() -> None:
    response = factsheet_redirect(scheme_slug="sbi-bluechip-fund")
    assert response.citation_url == AMFI_NAV_PERFORMANCE_URL
    assert response.response_type == "factsheet_redirect"


def test_out_of_scope_notice_lists_supported_coverage() -> None:
    response = out_of_scope_notice()
    _assert_contract(response, response_type="out_of_scope")
    body = response.body.lower()
    assert "10 hdfc mutual fund and quantum mutual fund" in body
    assert "procedures" in body
    assert urlparse(response.citation_url).hostname == "www.amfiindia.com"


def test_template_for_intent_maps_non_generation_buckets() -> None:
    advisory = template_for_intent(Intent.ADVISORY_OR_OPINION)
    performance = template_for_intent(
        Intent.PERFORMANCE_RETURNS, scheme_slug="hdfc-large-cap-fund-direct-growth"
    )
    scope = template_for_intent(Intent.OUT_OF_SCOPE)
    assert advisory.response_type == "refusal"
    assert performance.response_type == "factsheet_redirect"
    assert "hdfcfund.com" in performance.citation_url
    assert scope.response_type == "out_of_scope"
    with pytest.raises(ValueError, match="intent_has_no_refusal_template"):
        template_for_intent(Intent.FACTUAL_SCHEME)
