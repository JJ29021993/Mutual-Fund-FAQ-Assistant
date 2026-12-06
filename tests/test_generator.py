"""Unit tests for Phase 3 Task 3 grounded LLM generator (Groq token budget)."""

from __future__ import annotations

from typing import List

import pytest

from backend.app.config import MAX_RESPONSE_SENTENCES, is_url_allowed
from backend.app.guardrails.output_validator import count_sentences, render_validated
from backend.app.rag.generator import (
    GENERATOR_MAX_TOKENS,
    GENERATOR_TEMPERATURE,
    MAX_CONTEXT_CHARS,
    TARGET_PROMPT_TOKEN_BUDGET,
    GroundedGenerator,
    _SYSTEM_PROMPT,
    build_user_prompt,
    estimate_tokens,
    format_context_snippets,
    generate_grounded_answer,
    prompt_token_estimate,
    select_context_chunks,
    should_echo_fact_card,
)
from backend.app.rag.hybrid_retriever import RetrievalResult, RetrievedChunk
from backend.app.schemas import ValidatedResponse


def _chunk(
    *,
    chunk_id: str = "hdfc-mid-cap-fund-direct-growth:expense_ratio:abc12345",
    text: str = (
        "The expense ratio (Direct Plan TER) of HDFC Mid Cap Fund Direct Growth "
        "(Direct - Growth plan) is 0.73%."
    ),
    source_url: str = "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
    last_updated: str = "2026-11-29",
    scheme_slug: str = "hdfc-mid-cap-fund-direct-growth",
    scheme_name: str = "HDFC Mid Cap Fund Direct Growth",
    amc: str = "HDFC Mutual Fund",
    doc_type: str = "scheme_fact",
    fact_category: str = "expense_ratio",
    source_authority: str = "groww",
    fused_score: float = 0.05,
    as_of: str = "",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        source_url=source_url,
        last_updated=last_updated,
        scheme_slug=scheme_slug,
        scheme_name=scheme_name,
        amc=amc,
        doc_type=doc_type,
        fact_category=fact_category,
        source_authority=source_authority,
        fused_score=fused_score,
        as_of=as_of or None,
    )


def _retrieval(
    chunks: List[RetrievedChunk],
    *,
    reason: str = "ok",
    query: str = "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
    detected_fact_categories: List[str] | None = None,
) -> RetrievalResult:
    source_url = chunks[0].source_url if chunks else None
    last_updated = chunks[0].last_updated if chunks else None
    cats = detected_fact_categories
    if cats is None:
        cats = ["expense_ratio"] if chunks else []
    return RetrievalResult(
        query=query,
        scheme_slug="hdfc-mid-cap-fund-direct-growth" if chunks else None,
        chunks=chunks,
        source_url=source_url,
        last_updated=last_updated,
        detected_fact_categories=cats,
        reason=reason,
    )


def _assert_contract(response: ValidatedResponse, *, response_type: str = "answer") -> None:
    assert response.response_type == response_type
    assert 1 <= count_sentences(response.body) <= MAX_RESPONSE_SENTENCES
    assert is_url_allowed(response.citation_url)
    assert response.last_updated == "2026-11-29" or len(response.last_updated) == 10
    rendered = render_validated(response)
    assert "Last updated from sources:" in rendered
    assert response.citation_url in rendered


def test_format_context_prefers_fact_cards() -> None:
    profile = _chunk(
        chunk_id="hdfc-mid-cap-fund-direct-growth:scheme_profile:deadbeef",
        text="Expense ratio: 0.73%. Exit load: 1% within 1 year.",
        doc_type="scheme_profile",
        fact_category="",
        fused_score=0.09,
    )
    fact = _chunk(fused_score=0.04)
    formatted = format_context_snippets([profile, fact])
    # select_context_chunks orders before format; format alone keeps input order,
    # so call through select first.
    ordered = select_context_chunks([profile, fact], detected_fact_categories=[])
    formatted = format_context_snippets(ordered)
    assert formatted.index("expense_ratio") < formatted.index("scheme_profile")
    assert "0.73%" in formatted


def test_select_context_keeps_only_matching_fact_category() -> None:
    expense = _chunk(fused_score=0.05)
    lumpsum = _chunk(
        chunk_id="hdfc-mid-cap-fund-direct-growth:min_lumpsum:bbbbbbbb",
        text="The minimum lumpsum for HDFC Mid Cap Fund Direct Growth is ₹100.",
        fact_category="min_lumpsum",
        fused_score=0.04,
    )
    selected = select_context_chunks(
        [expense, lumpsum],
        detected_fact_categories=["expense_ratio"],
        query="What is the expense ratio?",
    )
    assert len(selected) == 1
    assert selected[0].fact_category == "expense_ratio"


def test_build_user_prompt_is_compact() -> None:
    prompt = build_user_prompt("What is the expense ratio?", [_chunk()])
    assert prompt.startswith("Q:")
    assert "CONTEXT:" in prompt
    assert "0.73%" in prompt
    assert estimate_tokens(prompt) < 80


def test_system_prompt_and_completion_cap_fit_groq_budget() -> None:
    assert GENERATOR_MAX_TOKENS == 128
    assert estimate_tokens(_SYSTEM_PROMPT) <= 120
    user = build_user_prompt(
        "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
        [_chunk()],
    )
    reserved = prompt_token_estimate(_SYSTEM_PROMPT, user)
    # Prompt + completion cap should stay near the TPM plan (~450).
    assert reserved <= 450
    assert estimate_tokens(_SYSTEM_PROMPT) + estimate_tokens(user) <= TARGET_PROMPT_TOKEN_BUDGET


def test_format_context_respects_max_chars() -> None:
    long_text = "Word " * 400
    formatted = format_context_snippets(
        [_chunk(text=long_text)],
        max_chars=200,
    )
    assert len(formatted) <= 200
    assert formatted.endswith("…")


def test_fact_card_echo_skips_llm() -> None:
    called = {"n": 0}

    def complete(system: str, user: str, temperature: float, max_tokens: int) -> str:
        called["n"] += 1
        return "should not run"

    result = generate_grounded_answer(
        "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
        _retrieval([_chunk()]),
        complete=complete,
    )
    assert called["n"] == 0
    assert result.used_llm is False
    assert result.reason == "fact_card_echo"
    _assert_contract(result.response)
    assert "0.73%" in result.response.body


def test_should_echo_false_for_overview() -> None:
    assert (
        should_echo_fact_card(
            "Tell me about HDFC Mid Cap Fund Direct Growth",
            [_chunk()],
            detected_fact_categories=["expense_ratio"],
        )
        is False
    )


def test_generator_uses_temperature_zero_and_max_tokens() -> None:
    """Overview / multi-snippet path still hits the LLM with tight caps."""
    seen: dict[str, object] = {}

    def complete(system: str, user: str, temperature: float, max_tokens: int) -> str:
        seen["temperature"] = temperature
        seen["max_tokens"] = max_tokens
        seen["system"] = system
        seen["user"] = user
        return (
            "HDFC Mid Cap Fund Direct Growth is an open-ended mid-cap scheme. "
            "Its Direct Growth expense ratio is 0.73%."
        )

    profile = _chunk(
        chunk_id="hdfc-mid-cap-fund-direct-growth:scheme_profile:deadbeef",
        text=(
            "HDFC Mid Cap Fund Direct Growth (Direct - Growth). "
            "Expense ratio: 0.73%. Exit load: 1% within 1 year. Min SIP: ₹100."
        ),
        doc_type="scheme_profile",
        fact_category="",
        fused_score=0.08,
    )
    query = "Tell me about HDFC Mid Cap Fund Direct Growth"
    result = GroundedGenerator(complete=complete).generate(
        query,
        _retrieval(
            [profile, _chunk()],
            query=query,
            detected_fact_categories=["expense_ratio", "exit_load"],
        ),
    )
    assert seen["temperature"] == GENERATOR_TEMPERATURE == 0.0
    assert seen["max_tokens"] == GENERATOR_MAX_TOKENS
    assert "CONTEXT" in str(seen["user"])
    assert result.used_llm is True
    assert result.reason == "ok"
    _assert_contract(result.response)
    assert "0.73%" in result.response.body


def test_generator_strips_hallucinated_urls_and_footer() -> None:
    def complete(system: str, user: str, temperature: float, max_tokens: int) -> str:
        return (
            "HDFC Mid Cap Fund Direct Growth is a mid-cap equity scheme. "
            "See https://evil.example/bad for more. "
            "Source: https://evil.example/bad\n"
            "Last updated from sources: 1999-01-01"
        )

    query = "Tell me about HDFC Mid Cap Fund Direct Growth"
    profile = _chunk(
        chunk_id="hdfc-mid-cap-fund-direct-growth:scheme_profile:deadbeef",
        text="Expense ratio: 0.73%. Exit load: 1% within 1 year.",
        doc_type="scheme_profile",
        fact_category="",
    )
    result = generate_grounded_answer(
        query,
        _retrieval(
            [profile],
            query=query,
            detected_fact_categories=["expense_ratio", "exit_load"],
        ),
        complete=complete,
    )
    _assert_contract(result.response)
    assert "evil.example" not in result.response.body
    assert result.response.citation_url == (
        "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
    )
    assert result.response.last_updated == "2026-11-29"


def test_generator_compacts_overlong_draft() -> None:
    def complete(system: str, user: str, temperature: float, max_tokens: int) -> str:
        return (
            "Sentence one states the fund is a mid-cap scheme. "
            "Sentence two notes the Direct Growth plan. "
            "Sentence three confirms published facts. "
            "Sentence four must be dropped by the validator."
        )

    query = "Tell me about HDFC Mid Cap Fund Direct Growth"
    profile = _chunk(
        doc_type="scheme_profile",
        fact_category="",
        text="Expense ratio: 0.73%. Exit load: 1% within 1 year.",
    )
    result = generate_grounded_answer(
        query,
        _retrieval(
            [profile],
            query=query,
            detected_fact_categories=["expense_ratio", "exit_load"],
        ),
        complete=complete,
    )
    _assert_contract(result.response)
    assert count_sentences(result.response.body) == MAX_RESPONSE_SENTENCES


def test_generator_falls_back_on_advisory_draft() -> None:
    def complete(system: str, user: str, temperature: float, max_tokens: int) -> str:
        return "You should buy this fund because we recommend it for high returns."

    query = "Tell me about HDFC Mid Cap Fund Direct Growth"
    profile = _chunk(
        doc_type="scheme_profile",
        fact_category="",
        text="Expense ratio: 0.73%.",
    )
    result = generate_grounded_answer(
        query,
        _retrieval(
            [profile],
            query=query,
            detected_fact_categories=["expense_ratio", "exit_load"],
        ),
        complete=complete,
    )
    assert result.used_llm is True
    assert result.response.response_type == "refusal"
    assert is_url_allowed(result.response.citation_url)


def test_empty_retrieval_skips_llm() -> None:
    called = {"n": 0}

    def complete(system: str, user: str, temperature: float, max_tokens: int) -> str:
        called["n"] += 1
        return "should not run"

    result = generate_grounded_answer(
        "What is the expense ratio of HDFC Mid Cap?",
        RetrievalResult(
            query="What is the expense ratio of HDFC Mid Cap?",
            scheme_slug="hdfc-mid-cap-fund-direct-growth",
            chunks=[],
            reason="below_relevance_threshold",
        ),
        complete=complete,
    )
    assert called["n"] == 0
    assert result.used_llm is False
    assert result.reason == "below_relevance_threshold"
    _assert_contract(result.response)
    assert "not present" in result.response.body.lower()


def test_llm_failure_returns_safe_refusal() -> None:
    def complete(system: str, user: str, temperature: float, max_tokens: int) -> str:
        raise RuntimeError("network_down")

    query = "Tell me about HDFC Mid Cap Fund Direct Growth"
    profile = _chunk(
        doc_type="scheme_profile",
        fact_category="",
        text="Expense ratio: 0.73%.",
    )
    result = generate_grounded_answer(
        query,
        _retrieval(
            [profile],
            query=query,
            detected_fact_categories=["expense_ratio", "exit_load"],
        ),
        complete=complete,
    )
    assert result.used_llm is False
    assert result.reason == "llm_unavailable"
    assert result.response.response_type == "refusal"
    assert is_url_allowed(result.response.citation_url)


@pytest.mark.parametrize(
    "query,body_snippet,fact_category,fact_text",
    [
        (
            "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
            "0.73%",
            "expense_ratio",
            (
                "The expense ratio (Direct Plan TER) of HDFC Mid Cap Fund Direct Growth "
                "(Direct - Growth plan) is 0.73%."
            ),
        ),
        (
            "What is the exit load of HDFC Mid Cap Fund Direct Growth?",
            "1%",
            "exit_load",
            (
                "The exit load for HDFC Mid Cap Fund Direct Growth (Direct - Growth plan) "
                "is: Exit load of 1% if redeemed within 1 year."
            ),
        ),
        (
            "What is the minimum SIP for HDFC Mid Cap Fund Direct Growth?",
            "100",
            "min_sip",
            (
                "The minimum SIP amount for HDFC Mid Cap Fund Direct Growth "
                "(Direct - Growth plan) is ₹100."
            ),
        ),
    ],
)
def test_grounded_answers_preserve_fact_numbers(
    query: str, body_snippet: str, fact_category: str, fact_text: str
) -> None:
    called = {"n": 0}

    def complete(system: str, user: str, temperature: float, max_tokens: int) -> str:
        called["n"] += 1
        return "should not run for single-attr echo"

    chunk = _chunk(text=fact_text, fact_category=fact_category)
    result = generate_grounded_answer(
        query,
        _retrieval(
            [chunk],
            query=query,
            detected_fact_categories=[fact_category],
        ),
        complete=complete,
    )
    assert called["n"] == 0
    assert result.reason == "fact_card_echo"
    _assert_contract(result.response)
    assert body_snippet in result.response.body


def test_max_context_chars_constant() -> None:
    assert MAX_CONTEXT_CHARS == 1200
