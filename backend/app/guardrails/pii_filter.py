"""Stage 1: Zero-persistence PII gate.

Deterministic detectors scan user input for prohibited personal data before any
logging, retrieval, LLM call, or thread persistence. Matched raw substrings are
never returned, logged, or attached to exceptions — only coarse ``pii_types``.
"""

from __future__ import annotations

import re
from typing import Callable, Iterable, List, Pattern, Set, Tuple

from backend.app.schemas import PIICheckResult, ValidatedResponse

# Official AMFI investor-education citation for the privacy notice.
PII_PRIVACY_CITATION_URL: str = (
    "https://www.amfiindia.com/investor-corner/knowledge-center/what-are-mutual-funds-new.html"
)
PII_PRIVACY_CITATION_LABEL: str = "AMFI Investor Education"
PII_PRIVACY_LAST_UPDATED: str = "2026-11-29"

PII_PRIVACY_BODY: str = (
    "Please do not share personal identifiers such as PAN, Aadhaar, account or "
    "folio numbers, OTPs, emails, or phone numbers. This assistant only answers "
    "public, scheme-level mutual fund facts and procedures."
)

# PAN: five letters, four digits, one letter. 4th char encodes entity type.
_PAN_ENTITY_TYPES = frozenset("PCHFATBLJG")
_PAN_RE: Pattern[str] = re.compile(r"\b([A-Za-z]{5})([0-9]{4})([A-Za-z])\b")

# Aadhaar: 12 digits starting 2-9, optional space/hyphen grouping (XXXX XXXX XXXX).
_AADHAAR_RE: Pattern[str] = re.compile(
    r"(?<!\d)([2-9]\d{3})[\s\-]?(\d{4})[\s\-]?(\d{4})(?!\d)"
)
# VID: 16-digit Virtual ID (often grouped 4x4).
_VID_RE: Pattern[str] = re.compile(
    r"(?<!\d)(\d{4})[\s\-]?(\d{4})[\s\-]?(\d{4})[\s\-]?(\d{4})(?!\d)"
)
_AADHAAR_CONTEXT_RE: Pattern[str] = re.compile(
    r"\b(aadhaar|aadhar|uidai|uid|vid)\b", re.IGNORECASE
)

# RFC-5322–practical email pattern (no catastrophic backtracking).
_EMAIL_RE: Pattern[str] = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)

# Indian mobile (+91 optional) and common international E.164-ish forms.
_PHONE_IN_RE: Pattern[str] = re.compile(
    r"(?<!\d)(?:\+91[\-\s]?|0)?([6-9]\d{9})(?!\d)"
)
_PHONE_INTL_RE: Pattern[str] = re.compile(
    r"(?<!\d)\+[1-9]\d{7,14}(?!\d)"
)
# OTP / account / folio contextual triggers.
_OTP_KEYWORD_RE: Pattern[str] = re.compile(r"\b(otp|one[\s\-]?time[\s\-]?password|passcode)\b", re.IGNORECASE)
_ACCOUNT_KEYWORD_RE: Pattern[str] = re.compile(
    r"\b(folio|account|a/?c|bank|demat|ifsc|micr)\b",
    re.IGNORECASE,
)
# Digits near a keyword (4–18). Amounts / years are filtered separately.
_DIGIT_RUN_RE: Pattern[str] = re.compile(r"(?<!\d)(\d[\d\s\-]{2,22}\d)(?!\d)")
_STANDALONE_ACCOUNT_RE: Pattern[str] = re.compile(r"(?<!\d)(\d{9,18})(?!\d)")

# Currency / amount / lock-in contexts that must not trip account/phone detectors.
_AMOUNT_PREFIX_RE: Pattern[str] = re.compile(
    r"(?:₹|rs\.?|inr|rupees?)\s*$",
    re.IGNORECASE,
)
_YEAR_RE: Pattern[str] = re.compile(r"^(?:19|20)\d{2}$")
_PERCENT_CONTEXT_RE: Pattern[str] = re.compile(r"%\s*$")

# Verhoeff checksum tables for Aadhaar validation.
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def _verhoeff_validate(number: str) -> bool:
    """Return True if ``number`` (digits only) passes the Verhoeff checksum."""
    if not number.isdigit():
        return False
    checksum = 0
    for i, ch in enumerate(reversed(number)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[i % 8][int(ch)]]
    return checksum == 0


def _digits_only(value: str) -> str:
    return re.sub(r"\D", "", value)


def _window_has(pattern: Pattern[str], text: str, start: int, end: int, radius: int = 40) -> bool:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    return pattern.search(text[lo:hi]) is not None


def _looks_like_amount(text: str, start: int) -> bool:
    prefix = text[max(0, start - 12) : start]
    return bool(_AMOUNT_PREFIX_RE.search(prefix)) or bool(_PERCENT_CONTEXT_RE.search(prefix))


def _is_benign_number(digits: str) -> bool:
    """Years and tiny counts that appear in factual MF questions."""
    if _YEAR_RE.match(digits):
        return True
    # Common SIP / lumpsum / lock-in magnitudes without currency marker nearby.
    if digits in {"1", "2", "3", "5", "10", "15", "30", "90", "100", "500", "1000", "5000", "10000"}:
        return True
    return False


def _detect_pan(text: str) -> bool:
    for match in _PAN_RE.finditer(text):
        letters, _digits, check = match.group(1), match.group(2), match.group(3)
        if letters[3].upper() not in _PAN_ENTITY_TYPES:
            continue
        if not check.isalpha():
            continue
        return True
    return False


def _detect_aadhaar_or_vid(text: str) -> bool:
    has_context = _AADHAAR_CONTEXT_RE.search(text) is not None

    for match in _AADHAAR_RE.finditer(text):
        digits = "".join(match.groups())
        if len(digits) != 12:
            continue
        if _looks_like_amount(text, match.start()):
            continue
        if _verhoeff_validate(digits) or has_context or _window_has(
            _AADHAAR_CONTEXT_RE, text, match.start(), match.end()
        ):
            return True

    for match in _VID_RE.finditer(text):
        digits = "".join(match.groups())
        if len(digits) != 16:
            continue
        # Avoid re-flagging two adjacent Aadhaar-shaped groups already handled.
        if has_context or _window_has(_AADHAAR_CONTEXT_RE, text, match.start(), match.end()):
            return True
        # Standalone 16-digit VID with valid structure (all digits) is blocked.
        if digits.isdigit() and not _looks_like_amount(text, match.start()):
            return True

    return False


def _detect_email(text: str) -> bool:
    return _EMAIL_RE.search(text) is not None


def _detect_phone(text: str) -> bool:
    for match in _PHONE_IN_RE.finditer(text):
        if _looks_like_amount(text, match.start()):
            continue
        # Indian mobiles (optional +91 / leading 0) are always blocked.
        return True

    for match in _PHONE_INTL_RE.finditer(text):
        if _looks_like_amount(text, match.start()):
            continue
        return True

    return False


def _nearby_digit_runs(text: str, keyword_span: Tuple[int, int]) -> Iterable[re.Match[str]]:
    lo = max(0, keyword_span[0] - 48)
    hi = min(len(text), keyword_span[1] + 48)
    for match in _DIGIT_RUN_RE.finditer(text, lo, hi):
        yield match


def _detect_otp(text: str) -> bool:
    for kw in _OTP_KEYWORD_RE.finditer(text):
        for num in _nearby_digit_runs(text, kw.span()):
            digits = _digits_only(num.group(1))
            if 4 <= len(digits) <= 8 and not _is_benign_number(digits):
                return True
    return False


def _detect_account_or_folio(text: str) -> bool:
    for kw in _ACCOUNT_KEYWORD_RE.finditer(text):
        kw_text = kw.group(0).lower().replace("\\", "/")
        for num in _nearby_digit_runs(text, kw.span()):
            digits = _digits_only(num.group(1))
            if not (4 <= len(digits) <= 18):
                continue
            if _is_benign_number(digits) or _looks_like_amount(text, num.start()):
                continue
            # Prefer meaningful lengths for account/folio (skip lone 4-digit years).
            if len(digits) >= 6 or kw_text in {"folio", "demat", "ifsc", "a/c", "bank"}:
                return True

    # Standalone long numeric account-like sequences (no currency prefix).
    for match in _STANDALONE_ACCOUNT_RE.finditer(text):
        digits = match.group(1)
        if _looks_like_amount(text, match.start()):
            continue
        if _is_benign_number(digits):
            continue
        # Skip sequences already classified as phone / aadhaar-shaped with context.
        if len(digits) == 10 and digits[0] in "6789":
            continue
        if len(digits) == 12 and digits[0] in "23456789":
            continue
        return True

    return False


def _build_privacy_response() -> ValidatedResponse:
    return ValidatedResponse(
        body=PII_PRIVACY_BODY,
        citation_url=PII_PRIVACY_CITATION_URL,
        citation_label=PII_PRIVACY_CITATION_LABEL,
        last_updated=PII_PRIVACY_LAST_UPDATED,
        response_type="pii_blocked",
    )


def check_pii(text: str) -> PIICheckResult:
    """Scan ``text`` for prohibited PII and return a structured result.

    On a hit, ``safe_response`` is a privacy notice suitable for HTTP 200
    ``response_type="pii_blocked"``. The matched raw values are discarded and
    never placed on the result object.
    """
    if not text or not text.strip():
        return PIICheckResult(blocked=False, pii_types=[], safe_response=None)

    found: Set[str] = set()

    # Order is intentional for stable ``pii_types`` reporting in tests.
    detectors: List[Tuple[str, Callable[[str], bool]]] = [
        ("pan", _detect_pan),
        ("aadhaar", _detect_aadhaar_or_vid),
        ("email", _detect_email),
        ("phone", _detect_phone),
        ("otp", _detect_otp),
        ("account_or_folio", _detect_account_or_folio),
    ]

    for label, detector in detectors:
        try:
            if detector(text):
                found.add(label)
        except Exception:
            # Fail closed on detector bugs without echoing user content.
            found.add(label)

    if not found:
        return PIICheckResult(blocked=False, pii_types=[], safe_response=None)

    ordered = [name for name, _ in detectors if name in found]
    return PIICheckResult(
        blocked=True,
        pii_types=ordered,
        safe_response=_build_privacy_response(),
    )
