"""Pydantic models for hybrid corpus chunks written to ``chunks.jsonl``."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from backend.app.config import is_url_allowed

DocType = Literal["scheme_fact", "scheme_profile", "procedural", "regulatory"]
SourceAuthority = Literal["amc", "groww", "amfi", "sebi", "mfcentral"]

TIER1_FACT_CATEGORIES = (
    "expense_ratio",
    "exit_load",
    "min_sip",
    "min_lumpsum",
    "lock_in_period",
    "riskometer",
    "benchmark_index",
    "investment_objective",
)

# Optional enrichment categories (emit only when source value is present).
TIER2_FACT_CATEGORIES = (
    "fund_manager",
    "launch_date",
    "stamp_duty",
    "tax_impact",
    "min_additional_investment",
    "aum",
    "nav",
)

# Categories refreshed on the Phase 7 daily job; use stable chunk_ids for upserts.
VOLATILE_FACT_CATEGORIES = frozenset({"nav", "aum"})

FACT_SYNONYMS: Dict[str, str] = {
    "expense_ratio": "TER, total expense ratio, annual charges, expense ratio percent",
    "exit_load": "exit load, redemption charge, back-end load, CDSC",
    "min_sip": "SIP minimum, min SIP, systematic investment plan, Rs, INR, rupees",
    "min_lumpsum": "minimum lumpsum, min investment, one-time investment, Rs, INR, rupees",
    "lock_in_period": "lock in, lockin, lock-in period, ELSS statutory lock-in",
    "riskometer": "SEBI riskometer, risk level, risk category, riskometer",
    "benchmark_index": "benchmark, TRI, total return index, index",
    "investment_objective": "investment objective, fund objective, scheme objective",
    "fund_manager": "fund manager, portfolio manager, managed by",
    "launch_date": "launch date, inception date, allotment date, started on",
    "stamp_duty": "stamp duty, stamp duty on mutual funds, purchase stamp duty, percent",
    "tax_impact": "tax impact, taxation, capital gains tax, LTCG, STCG, 80C",
    "min_additional_investment": (
        "minimum additional investment, additional purchase, top-up, "
        "SIP multiplier, Rs, INR, rupees"
    ),
    "aum": "AUM, assets under management, fund size, corpus, Rs, INR, rupees, crore, Cr",
    # NAV synonyms only — never add return/CAGR keywords (excluded-content gates).
    "nav": "NAV, net asset value, unit price, Rs, INR, rupees",
}


def make_chunk_id(namespace: str, category: str, text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return f"{namespace}:{category}:{digest}"


def make_volatile_chunk_id(namespace: str, category: str) -> str:
    """Stable id so daily NAV/AUM upserts replace prior volatile cards cleanly."""
    return f"{namespace}:{category}:volatile"


def content_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CorpusChunk(BaseModel):
    """One retrieval unit for ChromaDB + BM25."""

    chunk_id: str
    doc_type: DocType
    amc: str = ""
    scheme_slug: str
    scheme_name: str = ""
    plan_type: str = ""
    category: str = ""
    fact_category: str = ""
    text: str
    embed_text: str
    source_url: str
    source_authority: SourceAuthority
    provenance: str = "groww_reference"
    factsheet_url: str = ""
    reference_groww_url: str = ""
    last_updated: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    as_of: Optional[str] = None
    volatile: bool = False
    needs_review: bool = False
    content_sha256: str = ""

    @field_validator("source_url", "factsheet_url", "reference_groww_url")
    @classmethod
    def validate_allowed_urls(cls, value: str) -> str:
        if not value:
            return value
        if not is_url_allowed(value):
            raise ValueError(f"Disallowed URL in CorpusChunk: {value}")
        return value

    def chroma_metadata(self) -> Dict[str, Any]:
        """Scalar-only metadata accepted by ChromaDB."""
        meta: Dict[str, Any] = {
            "doc_type": self.doc_type,
            "amc": self.amc or "",
            "scheme_slug": self.scheme_slug,
            "scheme_name": self.scheme_name or "",
            "plan_type": self.plan_type or "",
            "category": self.category or "",
            "fact_category": self.fact_category or "",
            "source_url": self.source_url,
            "source_authority": self.source_authority,
            "provenance": self.provenance,
            "factsheet_url": self.factsheet_url or "",
            "reference_groww_url": self.reference_groww_url or "",
            "last_updated": self.last_updated,
            "volatile": self.volatile,
            "needs_review": self.needs_review,
            "content_sha256": self.content_sha256 or content_sha256(self.text),
        }
        if self.as_of:
            meta["as_of"] = self.as_of
        return meta


def authority_for_url(url: str) -> SourceAuthority:
    host = re.sub(r"^https?://(www\.)?", "", url.lower()).split("/")[0]
    if "hdfcfund.com" in host or "quantumamc.com" in host:
        return "amc"
    if "amfiindia.com" in host:
        return "amfi"
    if "sebi.gov.in" in host:
        return "sebi"
    if "mfcentral.com" in host:
        return "mfcentral"
    return "groww"


def build_embed_text(
    text: str,
    *,
    amc: str = "",
    aliases: Optional[list[str]] = None,
    fact_category: str = "",
) -> str:
    parts = [text]
    if amc:
        parts.append(amc)
    if aliases:
        parts.append(", ".join(aliases))
    synonyms = FACT_SYNONYMS.get(fact_category)
    if synonyms:
        parts.append(synonyms)
    return " | ".join(p for p in parts if p)
