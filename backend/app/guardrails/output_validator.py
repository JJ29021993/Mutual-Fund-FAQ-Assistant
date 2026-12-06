"""Stage 3: Output contract validator.

Finance-safe sentence splitting, single allowlisted citation enforcement,
deterministic last-updated footer metadata, and post-generation compliance
scans. Every LLM draft (and template-assisted body) is normalized into a
``ValidatedResponse`` or replaced with a safe refusal fallback.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

from backend.app.config import MAX_RESPONSE_SENTENCES, is_url_allowed
from backend.app.guardrails.refusal_templates import advisory_refusal, last_updated_footer
from backend.app.schemas import ResponseType, ValidatedResponse

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_FOOTER_LINE_RE = re.compile(
    r"^Last updated from sources:\s*\d{4}-\d{2}-\d{2}\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_SOURCE_LINE_RE = re.compile(
    r"^(?:Source|Citation)\s*:\s*\S.*$",
    re.IGNORECASE | re.MULTILINE,
)
_URL_RE = re.compile(r"https?://[^\s)\]}>\"'`]+", re.IGNORECASE)
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]*)\]\((https?://[^)]+)\)", re.IGNORECASE)
_TRAILING_URL_PUNCT = frozenset(".,;:!?")

# Sentence terminators. Decimals / abbreviations / URLs are protected first.
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])(?:\s+|$)")

# Single-token abbreviations whose trailing period is not a sentence boundary.
_ABBREVIATIONS = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "ltd",
        "pvt",
        "inc",
        "co",
        "corp",
        "llc",
        "no",
        "nos",
        "vs",
        "etc",
        "approx",
        "rs",
        "inr",
        "fig",
        "eq",
        "vol",
        "dept",
        "govt",
    }
)

# Multi-token dotted abbreviations written with internal periods (e.g., e.g.).
_MULTI_ABBREV_RE = re.compile(
    r"\b(?:e\.g|i\.e|viz|cf|a\.m|p\.m|u\.s|u\.k)\.",
    re.IGNORECASE,
)

# Advisory directives that must never reach the client.
_ADVISORY_RE = re.compile(
    r"\b("
    r"you should(?:\s+\w+){0,4}\s+(?:buy|invest|sell|choose|prefer|pick|hold)|"
    r"(?:we|i)\s+recommend|"
    r"recommended for you|"
    r"you must(?:\s+\w+){0,3}\s+(?:buy|invest)|"
    r"better returns than|"
    r"guaranteed returns?|"
    r"worth (?:buying|investing)|"
    r"good time to (?:buy|invest)"
    r")\b",
    re.IGNORECASE,
)

# Unauthorized performance / return claims (expense-ratio % alone is allowed).
_RETURN_CLAIM_RE = re.compile(
    r"("
    r"\b(?:cagr|xirr)\b|"
    r"\bpast performance\b|"
    r"\boutperformed?\b|"
    r"\b(?:returned|return(?:ed|s)?|annual(?:ised|ized)?\s+return(?:s)?)\b"
    r"[^.]{0,48}\d+(?:\.\d+)?\s*%|"
    r"\d+(?:\.\d+)?\s*%[^.]{0,48}\b"
    r"(?:cagr|xirr|return(?:s)?|annual(?:ised|ized)\s+return(?:s)?)\b"
    r")",
    re.IGNORECASE,
)

_PROTECT = "\ufffc"
_PROTECT_END = "\ufffd"


def format_last_updated_footer(last_updated: str) -> str:
    """Return the exact contract footer for a YYYY-MM-DD snapshot date."""
    return last_updated_footer(last_updated)


def _protect_spans(text: str, spans: Sequence[Tuple[int, int]]) -> str:
    if not spans:
        return text
    chars = list(text)
    for start, end in sorted(spans, key=lambda s: s[0], reverse=True):
        for i in range(start, end):
            if chars[i] == ".":
                chars[i] = _PROTECT
            elif chars[i] in ".!?":
                chars[i] = _PROTECT_END if chars[i] != "." else _PROTECT
    return "".join(chars)


def _restore_protected(text: str) -> str:
    return text.replace(_PROTECT, ".").replace(_PROTECT_END, ".")


def _url_span(match: re.Match[str]) -> Tuple[int, int]:
    """Return URL span with trailing sentence punctuation excluded."""
    start, end = match.span()
    while end > start and match.string[end - 1] in _TRAILING_URL_PUNCT:
        end -= 1
    return start, end


def _protection_spans(text: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []

    for match in _URL_RE.finditer(text):
        spans.append(_url_span(match))

    for match in _MULTI_ABBREV_RE.finditer(text):
        spans.append(match.span())

    # Decimal / percent figures: 0.75%, 1.00, Rs. handled via abbrev list.
    for match in re.finditer(r"\d+\.\d+", text):
        spans.append(match.span())

    # Single-token abbreviations ending with a period (Rs., Ltd., No., Mr.).
    for match in re.finditer(r"\b([A-Za-z]+)\.", text):
        if match.group(1).lower() in _ABBREVIATIONS:
            spans.append(match.span())

    return spans


def split_sentences(text: str) -> List[str]:
    """Split ``text`` into sentences without false breaks on finance tokens."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []

    protected = _protect_spans(cleaned, _protection_spans(cleaned))
    parts = _SENTENCE_END_RE.split(protected)
    sentences: List[str] = []
    for part in parts:
        piece = _restore_protected(part).strip()
        if not piece:
            continue
        # Ensure each sentence ends with terminal punctuation when original had it.
        if piece[-1] not in ".!?" and cleaned.rstrip()[-1:] in ".!?":
            # Trailing fragment without terminator — keep as-is.
            pass
        sentences.append(piece)
    return sentences


def count_sentences(text: str) -> int:
    """Return the finance-safe sentence count for ``text``."""
    return len(split_sentences(text))


def strip_inline_urls(text: str) -> str:
    """Remove markdown links and bare URLs from body text."""
    if not text:
        return ""

    def _md_repl(match: re.Match[str]) -> str:
        label = (match.group(1) or "").strip()
        return label

    without_md = _MARKDOWN_LINK_RE.sub(_md_repl, text)
    without_urls = _URL_RE.sub("", without_md)
    # Collapse whitespace left by removals; keep paragraph breaks.
    without_urls = re.sub(r"[ \t]+\n", "\n", without_urls)
    without_urls = re.sub(r"[ \t]{2,}", " ", without_urls)
    without_urls = re.sub(r" ?\(\s*\)", "", without_urls)
    return without_urls.strip(" \t")


def _strip_contract_chrome(text: str) -> str:
    """Drop Source/Citation lines and last-updated footers from an LLM draft."""
    cleaned = _FOOTER_LINE_RE.sub("", text or "")
    cleaned = _SOURCE_LINE_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def compact_to_max_sentences(
    text: str,
    *,
    max_sentences: int = MAX_RESPONSE_SENTENCES,
) -> str:
    """Keep the first ``max_sentences`` sentences; drop any remainder cleanly."""
    sentences = split_sentences(text)
    if not sentences:
        return ""
    kept = sentences[: max(1, max_sentences)]
    # Normalize spacing between sentences.
    normalized: List[str] = []
    for sentence in kept:
        s = sentence.strip()
        if s and s[-1] not in ".!?":
            s = f"{s}."
        normalized.append(s)
    return " ".join(normalized)


def scan_compliance(text: str) -> Optional[str]:
    """Return a short violation code if body text fails post-gen compliance.

    Matched substrings are never returned — only coarse codes suitable for logs.
    """
    if not text or not text.strip():
        return "empty_body"
    if _ADVISORY_RE.search(text):
        return "advisory_directive"
    if _RETURN_CLAIM_RE.search(text):
        return "return_claim"
    return None


def _fallback_refusal(*, last_updated: Optional[str]) -> ValidatedResponse:
    # Invalid dates fall through to the manifest snapshot inside advisory_refusal.
    safe_date = last_updated if last_updated and _DATE_RE.fullmatch(last_updated) else None
    return advisory_refusal(last_updated=safe_date)


def validate_output(
    draft: str,
    *,
    source_url: str,
    last_updated: str,
    citation_label: Optional[str] = None,
    response_type: ResponseType = "answer",
    max_sentences: int = MAX_RESPONSE_SENTENCES,
    fallback: Optional[ValidatedResponse] = None,
) -> ValidatedResponse:
    """Normalize an LLM/template draft into a contract-compliant response.

    Steps:
      1. Strip hallucinated Source/footer chrome and inline URLs from the body.
      2. Enforce ``1 <= sentence_count <= max_sentences`` via truncation.
      3. Attach exactly one verified allowlisted ``source_url``.
      4. Stamp ``last_updated`` (footer is rendered from this field).
      5. Reject advisory / unauthorized return claims and fall back to refusal.
    """
    if not _DATE_RE.fullmatch(last_updated or ""):
        return fallback or _fallback_refusal(last_updated=None)

    safe_fallback = fallback or _fallback_refusal(last_updated=last_updated)

    if not is_url_allowed(source_url):
        return safe_fallback

    body_raw = strip_inline_urls(_strip_contract_chrome(draft or ""))
    # Drop residual citation chrome that may have lost its URL.
    body_raw = _SOURCE_LINE_RE.sub("", body_raw).strip()

    if not body_raw:
        return safe_fallback

    body = compact_to_max_sentences(body_raw, max_sentences=max_sentences)
    if not body or count_sentences(body) < 1:
        return safe_fallback

    violation = scan_compliance(body)
    if violation is not None:
        return safe_fallback

    # Body must not still contain a URL after stripping.
    if _URL_RE.search(body):
        return safe_fallback

    return ValidatedResponse(
        body=body,
        citation_url=source_url.strip(),
        citation_label=citation_label,
        last_updated=last_updated,
        response_type=response_type,
    )


def render_validated(response: ValidatedResponse) -> str:
    """Compose body + single Source line + mandatory footer for display/tests."""
    return (
        f"{response.body}\n\n"
        f"Source: {response.citation_url}\n"
        f"{format_last_updated_footer(response.last_updated)}"
    )
