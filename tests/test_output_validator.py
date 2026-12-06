"""Unit tests for Stage 3 output contract validator."""

from __future__ import annotations

import re
from urllib.parse import urlparse

import pytest

from backend.app.config import MAX_RESPONSE_SENTENCES, is_url_allowed
from backend.app.guardrails.output_validator import (
    compact_to_max_sentences,
    count_sentences,
    format_last_updated_footer,
    render_validated,
    scan_compliance,
    split_sentences,
    strip_inline_urls,
    validate_output,
)
from backend.app.guardrails.refusal_templates import advisory_refusal
from backend.app.schemas import ValidatedResponse

_FOOTER_RE = re.compile(r"^Last updated from sources: \d{4}-\d{2}-\d{2}$")
_URL_RE = re.compile(r"https?://[^\s)]+")

_SOURCE = "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth"
_LAST_UPDATED = "2026-11-29"
_LABEL = "Groww scheme page"


def _assert_contract(response: ValidatedResponse, *, response_type: str) -> None:
    assert response.response_type == response_type
    assert 1 <= count_sentences(response.body) <= MAX_RESPONSE_SENTENCES
    assert not _URL_RE.search(response.body)
    assert is_url_allowed(response.citation_url)
    rendered = render_validated(response)
    assert _URL_RE.findall(rendered) == [response.citation_url]
    footer = rendered.strip().splitlines()[-1]
    assert _FOOTER_RE.match(footer)
    assert footer == format_last_updated_footer(response.last_updated)


# ---------------------------------------------------------------------------
# Finance-safe sentence splitter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "The expense ratio of HDFC Mid Cap Fund Direct Growth is 0.75%.",
            1,
        ),
        (
            "The minimum SIP is Rs. 500. The lumpsum minimum is Rs. 1000.",
            2,
        ),
        (
            "Exit load is 1.00% if redeemed within 1 year. After that it is Nil.",
            2,
        ),
        (
            "See No. 3 in the SID. Ltd. disclosures apply. e.g. lock-in rules.",
            3,
        ),
        (
            "Details are at https://www.hdfcfund.com/page. More facts follow.",
            2,
        ),
        (
            "Mr. Sharma manages the fund. The benchmark is Nifty 50 TRI.",
            2,
        ),
    ],
)
def test_finance_safe_sentence_split(text: str, expected: int) -> None:
    sentences = split_sentences(text)
    assert len(sentences) == expected
    assert count_sentences(text) == expected
    # Decimals and Rs. must remain intact inside a sentence.
    joined = " ".join(sentences)
    if "0.75%" in text:
        assert "0.75%" in joined
    if "Rs. 500" in text:
        assert "Rs. 500" in joined
    if "1.00%" in text:
        assert "1.00%" in joined


def test_compact_truncates_to_three_sentences() -> None:
    draft = (
        "Sentence one is here. Sentence two is here. "
        "Sentence three is here. Sentence four must go. Sentence five too."
    )
    compact = compact_to_max_sentences(draft)
    assert count_sentences(compact) == MAX_RESPONSE_SENTENCES == 3
    assert "four" not in compact
    assert "five" not in compact
    assert compact.startswith("Sentence one")


# ---------------------------------------------------------------------------
# Citation / URL stripping
# ---------------------------------------------------------------------------


def test_strip_inline_urls_removes_bare_and_markdown_links() -> None:
    text = (
        "Expense ratio is 0.75% per https://evil.example/x "
        "and also [click](https://blog.spam/y). Done."
    )
    cleaned = strip_inline_urls(text)
    assert "http" not in cleaned.lower()
    assert "evil" not in cleaned
    assert "spam" not in cleaned
    assert "0.75%" in cleaned
    assert "click" in cleaned


def test_validate_strips_hallucinated_links_and_attaches_verified_citation() -> None:
    draft = (
        "The expense ratio of HDFC Mid Cap Fund Direct Growth is 0.71%. "
        "See https://random-blog.com/fake for details. "
        "Source: https://phishing.example/page\n"
        "Last updated from sources: 1999-01-01"
    )
    response = validate_output(
        draft,
        source_url=_SOURCE,
        last_updated=_LAST_UPDATED,
        citation_label=_LABEL,
    )
    _assert_contract(response, response_type="answer")
    assert response.citation_url == _SOURCE
    assert response.last_updated == _LAST_UPDATED
    assert "random-blog" not in response.body
    assert "phishing" not in response.body
    assert "1999-01-01" not in response.body
    assert "0.71%" in response.body


def test_disallowed_citation_falls_back_to_refusal() -> None:
    response = validate_output(
        "The expense ratio is 0.71%.",
        source_url="https://not-allowed.example/page",
        last_updated=_LAST_UPDATED,
    )
    assert response.response_type == "refusal"
    assert is_url_allowed(response.citation_url)
    host = (urlparse(response.citation_url).hostname or "").lower()
    assert host in {"amfiindia.com", "www.amfiindia.com"}


def test_exactly_one_citation_in_rendered_output() -> None:
    response = validate_output(
        "The SEBI riskometer for HDFC Mid Cap Fund Direct Growth is Very High.",
        source_url=_SOURCE,
        last_updated=_LAST_UPDATED,
    )
    rendered = render_validated(response)
    assert len(_URL_RE.findall(rendered)) == 1


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------


def test_footer_formatter() -> None:
    footer = format_last_updated_footer(_LAST_UPDATED)
    assert footer == "Last updated from sources: 2026-11-29"
    assert _FOOTER_RE.match(footer)


def test_invalid_last_updated_falls_back() -> None:
    response = validate_output(
        "The expense ratio is 0.71%.",
        source_url=_SOURCE,
        last_updated="29-11-2026",
    )
    assert response.response_type == "refusal"


# ---------------------------------------------------------------------------
# Post-gen compliance scan
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,code",
    [
        ("You should buy HDFC Mid Cap Fund now.", "advisory_directive"),
        ("We recommend Quantum Flexi Cap for your goal.", "advisory_directive"),
        ("This scheme is recommended for you.", "advisory_directive"),
        ("The fund returned 18.5% last year.", "return_claim"),
        ("Its 3-year CAGR is 22.4%.", "return_claim"),
        ("XIRR of the SIP is 15%.", "return_claim"),
        ("Past performance shows strong gains.", "return_claim"),
    ],
)
def test_scan_compliance_flags_violations(text: str, code: str) -> None:
    assert scan_compliance(text) == code


@pytest.mark.parametrize(
    "text",
    [
        "The expense ratio of HDFC Mid Cap Fund Direct Growth is 0.71%.",
        "Exit load is 1% if redeemed within 1 year.",
        "Minimum SIP is Rs. 100.",
        "Quantum ELSS Tax Saver Fund has a 3 year statutory lock-in.",
    ],
)
def test_scan_compliance_allows_factual_percentages(text: str) -> None:
    assert scan_compliance(text) is None


def test_advisory_draft_falls_back_to_safe_refusal() -> None:
    response = validate_output(
        "You should buy HDFC Mid Cap Fund. It looks attractive.",
        source_url=_SOURCE,
        last_updated=_LAST_UPDATED,
    )
    assert response.response_type == "refusal"
    assert "you should" not in response.body.lower()
    assert "recommend" not in response.body.lower()
    _assert_contract(response, response_type="refusal")


def test_return_claim_draft_falls_back_to_safe_refusal() -> None:
    response = validate_output(
        "HDFC Mid Cap Fund delivered 21% CAGR over 5 years.",
        source_url=_SOURCE,
        last_updated=_LAST_UPDATED,
    )
    assert response.response_type == "refusal"
    assert "cagr" not in response.body.lower()
    _assert_contract(response, response_type="refusal")


def test_custom_fallback_is_honoured() -> None:
    custom = advisory_refusal(education="SEBI", last_updated=_LAST_UPDATED)
    response = validate_output(
        "We recommend this fund.",
        source_url=_SOURCE,
        last_updated=_LAST_UPDATED,
        fallback=custom,
    )
    assert response is custom or response == custom
    assert urlparse(response.citation_url).hostname == "investor.sebi.gov.in"


# ---------------------------------------------------------------------------
# Happy path / edge cases
# ---------------------------------------------------------------------------


def test_valid_factual_draft_passes() -> None:
    draft = (
        "The expense ratio of HDFC Mid Cap Fund Direct Growth is 0.71%. "
        "This is the Direct - Growth plan TER."
    )
    response = validate_output(
        draft,
        source_url=_SOURCE,
        last_updated=_LAST_UPDATED,
        citation_label=_LABEL,
    )
    _assert_contract(response, response_type="answer")
    assert response.citation_label == _LABEL
    assert "0.71%" in response.body
    assert count_sentences(response.body) == 2


def test_four_sentence_draft_is_auto_compacted() -> None:
    draft = (
        "Fact one is stated. Fact two is stated. "
        "Fact three is stated. Fact four should be dropped."
    )
    response = validate_output(
        draft,
        source_url=_SOURCE,
        last_updated=_LAST_UPDATED,
    )
    _assert_contract(response, response_type="answer")
    assert count_sentences(response.body) == 3
    assert "four" not in response.body


def test_empty_draft_falls_back() -> None:
    response = validate_output(
        "   ",
        source_url=_SOURCE,
        last_updated=_LAST_UPDATED,
    )
    assert response.response_type == "refusal"


def test_url_only_draft_falls_back() -> None:
    response = validate_output(
        "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
        source_url=_SOURCE,
        last_updated=_LAST_UPDATED,
    )
    assert response.response_type == "refusal"
