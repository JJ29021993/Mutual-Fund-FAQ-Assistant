"""Deterministic refusal, factsheet-redirect, and out-of-scope templates.

Each template is a two-sentence body plus exactly one allowlisted citation and
the manifest snapshot date. No model is called, and no user text is copied in.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Literal, Optional
from urllib.parse import urlparse

from backend.app.config import get_settings
from backend.app.guardrails.intent_router import Intent
from backend.app.manifest_schema import SchemeSource, SourcesManifest, load_sources_manifest
from backend.app.schemas import ValidatedResponse

# Official AMFI fund-performance portal, used when no single AMC factsheet applies.
AMFI_NAV_PERFORMANCE_URL: str = "https://www.amfiindia.com/otherdata/fund-performance"
AMFI_NAV_PERFORMANCE_LABEL: str = "AMFI Fund Performance"

_FOOTER_RE = re.compile(r"^Last updated from sources: \d{4}-\d{2}-\d{2}$")
_URL_RE = re.compile(r"https?://[^\s)]+")

EducationAuthority = Literal["AMFI", "SEBI"]

_ADVISORY_BODY = (
    "This assistant provides facts-only mutual fund information and cannot offer "
    "investment advice or scheme comparisons. Official investor education material "
    "explains mutual fund concepts in neutral terms."
)
_FACTSHEET_BODY = (
    "This assistant does not compute returns or compare performance. "
    "Published figures are available only in the official AMC factsheet."
)
_AMFI_PERFORMANCE_BODY = (
    "This assistant does not compute returns or compare performance. "
    "Published NAV and performance figures are available on the official AMFI portal."
)
_OUT_OF_SCOPE_BODY = (
    "This assistant answers factual questions about 10 HDFC Mutual Fund and Quantum "
    "Mutual Fund Direct Growth schemes and general mutual fund procedures such as "
    "statement downloads. Other funds, products, and topics are outside this scope."
)


@lru_cache(maxsize=1)
def _manifest() -> SourcesManifest:
    return load_sources_manifest(get_settings().sources_manifest_path)


def last_updated_footer(last_updated: str) -> str:
    """Format the mandatory snapshot footer."""
    line = f"Last updated from sources: {last_updated}"
    if not _FOOTER_RE.match(line):
        raise ValueError("invalid_last_updated")
    return line


def render_template(response: ValidatedResponse) -> str:
    """Compose body, the single citation, and the last-updated footer."""
    return (
        f"{response.body}\n\n"
        f"Source: {response.citation_url}\n"
        f"{last_updated_footer(response.last_updated)}"
    )


def _snapshot_date(last_updated: Optional[str]) -> str:
    if last_updated is None:
        return _manifest().last_reviewed
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", last_updated):
        raise ValueError("invalid_last_updated")
    return last_updated


def _education_source(authority: EducationAuthority) -> tuple[str, str]:
    for doc in _manifest().procedural_and_regulatory_sources:
        if doc.use_for_refusal_education and doc.authority == authority:
            return str(doc.source_url), doc.title
    raise RuntimeError("missing_refusal_education_source")


def _normalize_amc(amc: Optional[str]) -> Optional[str]:
    if not amc or not amc.strip():
        return None
    key = amc.strip().lower()
    if "hdfc" in key:
        return "HDFC Mutual Fund"
    if "quantum" in key:
        return "Quantum Mutual Fund"
    return None


def _scheme_for(scheme_slug: Optional[str], amc: Optional[str]) -> Optional[SchemeSource]:
    schemes = _manifest().schemes
    if scheme_slug:
        for scheme in schemes:
            if scheme.scheme_slug == scheme_slug:
                return scheme
    canonical_amc = _normalize_amc(amc)
    if canonical_amc:
        for scheme in schemes:
            if scheme.amc == canonical_amc:
                return scheme
    return None


def _assert_two_sentences(body: str) -> None:
    sentences = re.findall(r"[^.!?]+[.!?]", body.strip())
    if len(sentences) != 2:
        raise ValueError("template_sentence_count")
    if _URL_RE.search(body):
        raise ValueError("template_body_contains_url")


def advisory_refusal(
    *,
    last_updated: Optional[str] = None,
    education: EducationAuthority = "AMFI",
) -> ValidatedResponse:
    """Facts-only refusal with one AMFI or SEBI investor-education citation."""
    _assert_two_sentences(_ADVISORY_BODY)
    citation_url, citation_label = _education_source(education)
    return ValidatedResponse(
        body=_ADVISORY_BODY,
        citation_url=citation_url,
        citation_label=citation_label,
        last_updated=_snapshot_date(last_updated),
        response_type="refusal",
    )


def factsheet_redirect(
    *,
    scheme_slug: Optional[str] = None,
    amc: Optional[str] = None,
    last_updated: Optional[str] = None,
) -> ValidatedResponse:
    """Point performance queries at one AMC factsheet, or the AMFI portal."""
    scheme = _scheme_for(scheme_slug, amc)
    if scheme is None:
        body = _AMFI_PERFORMANCE_BODY
        citation_url = AMFI_NAV_PERFORMANCE_URL
        citation_label = AMFI_NAV_PERFORMANCE_LABEL
    else:
        body = _FACTSHEET_BODY
        citation_url = str(scheme.factsheet_url)
        citation_label = f"{scheme.amc} Factsheet"
    _assert_two_sentences(body)
    host = (urlparse(citation_url).hostname or "").lower()
    if scheme is None and host not in {"amfiindia.com", "www.amfiindia.com"}:
        raise ValueError("amfi_portal_host")
    if scheme is not None and host not in {
        "hdfcfund.com",
        "www.hdfcfund.com",
        "quantumamc.com",
        "www.quantumamc.com",
    }:
        raise ValueError("factsheet_host")
    return ValidatedResponse(
        body=body,
        citation_url=citation_url,
        citation_label=citation_label,
        last_updated=_snapshot_date(last_updated),
        response_type="factsheet_redirect",
    )


def out_of_scope_notice(*, last_updated: Optional[str] = None) -> ValidatedResponse:
    """Scope notice covering the 10 supported schemes, with one AMFI link."""
    _assert_two_sentences(_OUT_OF_SCOPE_BODY)
    citation_url, citation_label = _education_source("AMFI")
    return ValidatedResponse(
        body=_OUT_OF_SCOPE_BODY,
        citation_url=citation_url,
        citation_label=citation_label,
        last_updated=_snapshot_date(last_updated),
        response_type="out_of_scope",
    )


def template_for_intent(
    intent: Intent,
    *,
    scheme_slug: Optional[str] = None,
    amc: Optional[str] = None,
    last_updated: Optional[str] = None,
    education: EducationAuthority = "AMFI",
) -> ValidatedResponse:
    """Build the deterministic template for a non-generation intent."""
    if intent is Intent.ADVISORY_OR_OPINION:
        return advisory_refusal(last_updated=last_updated, education=education)
    if intent is Intent.PERFORMANCE_RETURNS:
        return factsheet_redirect(scheme_slug=scheme_slug, amc=amc, last_updated=last_updated)
    if intent is Intent.OUT_OF_SCOPE:
        return out_of_scope_notice(last_updated=last_updated)
    raise ValueError("intent_has_no_refusal_template")
