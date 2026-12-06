"""Unit tests for Stage 1 zero-persistence PII filter."""

from __future__ import annotations

import re

import pytest

from backend.app.config import is_url_allowed
from backend.app.guardrails.pii_filter import (
    PII_PRIVACY_BODY,
    PII_PRIVACY_CITATION_URL,
    check_pii,
)
from backend.app.schemas import PIICheckResult, ValidatedResponse

# Synthetic fixtures only — never production identifiers.
_SYN_PAN = "ABCPE1234F"
_SYN_AADHAAR = "2345 6789 0124"  # Verhoeff-valid
_SYN_AADHAAR_COMPACT = "234567890124"
_SYN_VID = "1234 5678 9012 3456"
_SYN_EMAIL = "investor.demo@example.com"
_SYN_PHONE = "9876543210"
_SYN_PHONE_91 = "+91-9876543210"
_SYN_OTP = "482913"
_SYN_FOLIO = "123456789012"


def _assert_blocked(result: PIICheckResult, *expected_types: str) -> None:
    assert result.blocked is True
    for pii_type in expected_types:
        assert pii_type in result.pii_types
    assert result.safe_response is not None
    assert isinstance(result.safe_response, ValidatedResponse)
    assert result.safe_response.response_type == "pii_blocked"
    assert result.safe_response.body == PII_PRIVACY_BODY
    assert result.safe_response.citation_url == PII_PRIVACY_CITATION_URL
    assert is_url_allowed(result.safe_response.citation_url)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", result.safe_response.last_updated)


def _assert_clean(result: PIICheckResult) -> None:
    assert result.blocked is False
    assert result.pii_types == []
    assert result.safe_response is None


def test_clean_factual_query_passes() -> None:
    _assert_clean(
        check_pii("What is the expense ratio of HDFC Mid Cap Fund Direct Growth?")
    )


@pytest.mark.parametrize(
    "text,expected",
    [
        (f"My PAN is {_SYN_PAN}", ("pan",)),
        (f"pan:{_SYN_PAN.lower()}", ("pan",)),
        (f"Aadhaar {_SYN_AADHAAR}", ("aadhaar",)),
        (f"UID {_SYN_AADHAAR_COMPACT}", ("aadhaar",)),
        (f"VID {_SYN_VID}", ("aadhaar",)),
        (f"Email me at {_SYN_EMAIL}", ("email",)),
        (f"Call {_SYN_PHONE}", ("phone",)),
        (f"Mobile {_SYN_PHONE_91}", ("phone",)),
        (f"OTP {_SYN_OTP} for login", ("otp",)),
        (f"My folio number is {_SYN_FOLIO}", ("account_or_folio",)),
        (f"bank a/c 987654321098", ("account_or_folio",)),
        (f"demat 12345678", ("account_or_folio",)),
    ],
)
def test_blocks_each_pii_type(text: str, expected: tuple[str, ...]) -> None:
    result = check_pii(text)
    _assert_blocked(result, *expected)
    # Matched raw values must never appear in the safe response payload.
    for fragment in (
        _SYN_PAN,
        _SYN_AADHAAR,
        _SYN_AADHAAR_COMPACT,
        _SYN_VID.replace(" ", ""),
        _SYN_EMAIL,
        _SYN_PHONE,
        _SYN_OTP,
        _SYN_FOLIO,
    ):
        assert fragment not in result.safe_response.body
        assert fragment not in (result.safe_response.citation_url or "")


def test_multiple_pii_types_reported_without_raw_values() -> None:
    text = f"PAN {_SYN_PAN} and phone {_SYN_PHONE_91}"
    result = check_pii(text)
    _assert_blocked(result, "pan", "phone")
    assert _SYN_PAN not in str(result.model_dump())
    assert _SYN_PHONE not in str(result.model_dump())


@pytest.mark.parametrize(
    "text",
    [
        "What is the min SIP? Rs 500 SIP is common for many schemes.",
        "HDFC Mid Cap has a 3 year lock-in? No — only ELSS has a 3-year lock-in.",
        "Expense ratio is 0.75% and exit load is 1% within 15 days.",
        "How do I download my account statement or capital gains report?",
        "What is the lock-in period for Quantum ELSS Tax Saver Fund?",
        "Minimum lumpsum is ₹500 for Quantum Flexi Cap Fund Direct Growth.",
        "SEBI riskometer shows Very High for these Direct Growth schemes.",
        "Is the benchmark NIFTY 500 Total Return Index?",
    ],
)
def test_false_positives_not_blocked(text: str) -> None:
    _assert_clean(check_pii(text))


def test_invalid_pan_entity_type_not_blocked() -> None:
    # 4th character 'Z' is not a valid PAN entity type -> ignore.
    _assert_clean(check_pii("Reference code ABCZE1234F in the brochure"))


def test_aadhaar_shaped_without_checksum_or_context_not_blocked() -> None:
    # Fails Verhoeff and has no aadhaar/uid cue.
    _assert_clean(check_pii("Reference id 234567890123 in the document index"))


def test_empty_and_whitespace_are_clean() -> None:
    _assert_clean(check_pii(""))
    _assert_clean(check_pii("   \n\t  "))
