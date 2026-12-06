"""Pydantic schemas and loader for the canonical corpus source manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, HttpUrl, field_validator, model_validator

from backend.app.config import (
    ALLOWED_DOMAINS,
    OFFICIAL_AMC_DOMAINS,
    SUPPORTED_AMCS,
    is_url_allowed,
)


def _assert_allowed_url(value: HttpUrl) -> HttpUrl:
    url_str = str(value)
    if not is_url_allowed(url_str):
        host = urlparse(url_str).hostname
        raise ValueError(
            f"URL '{url_str}' (host='{host}') is not in ALLOWED_DOMAINS: {sorted(ALLOWED_DOMAINS)}"
        )
    return value


class SchemeSource(BaseModel):
    """Canonical definition for a supported Direct Growth mutual fund scheme."""

    scheme_slug: str = Field(..., min_length=3, pattern=r"^[a-z0-9-]+$")
    scheme_name: str = Field(..., min_length=5)
    amc: Literal["HDFC Mutual Fund", "Quantum Mutual Fund"]
    category: str = Field(..., min_length=3)
    plan_type: Literal["Direct - Growth"] = "Direct - Growth"
    aliases: List[str] = Field(..., min_length=2)
    reference_groww_url: HttpUrl
    official_scheme_url: HttpUrl
    sid_kim_url: HttpUrl
    factsheet_url: HttpUrl

    @field_validator("reference_groww_url")
    @classmethod
    def validate_groww_url(cls, value: HttpUrl) -> HttpUrl:
        _assert_allowed_url(value)
        host = (urlparse(str(value)).hostname or "").lower()
        if host not in {"groww.in", "www.groww.in"}:
            raise ValueError(f"reference_groww_url must be on groww.in, got '{host}'")
        return value

    @field_validator("official_scheme_url", "sid_kim_url", "factsheet_url")
    @classmethod
    def validate_amc_url(cls, value: HttpUrl) -> HttpUrl:
        _assert_allowed_url(value)
        host = (urlparse(str(value)).hostname or "").lower()
        if host not in OFFICIAL_AMC_DOMAINS:
            raise ValueError(
                f"AMC source URL must belong to OFFICIAL_AMC_DOMAINS, got '{host}'"
            )
        return value


class ReferenceDocumentSource(BaseModel):
    """Procedural or regulatory source document (AMFI, SEBI, MF Central, Groww Help)."""

    source_id: str = Field(..., min_length=3, pattern=r"^[a-z0-9-_]+$")
    title: str = Field(..., min_length=5)
    doc_type: Literal["procedural", "regulatory"]
    authority: Literal["AMFI", "SEBI", "MF Central", "Groww Help"]
    topics: List[str] = Field(..., min_length=1)
    source_url: HttpUrl
    description: str = Field(..., min_length=10)
    use_for_refusal_education: bool = False

    @field_validator("source_url")
    @classmethod
    def validate_source_url(cls, value: HttpUrl) -> HttpUrl:
        return _assert_allowed_url(value)


class SourcesManifest(BaseModel):
    """Top-level manifest schema for all allowed corpus sources."""

    manifest_version: str = Field(..., pattern=r"^\d+\.\d+\.\d+$")
    last_reviewed: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    schemes: List[SchemeSource] = Field(..., min_length=10, max_length=10)
    procedural_and_regulatory_sources: List[ReferenceDocumentSource] = Field(..., min_length=4)

    @model_validator(mode="after")
    def validate_uniqueness_and_amc_coverage(self) -> "SourcesManifest":
        slugs = [s.scheme_slug for s in self.schemes]
        if len(slugs) != len(set(slugs)):
            raise ValueError("Duplicate scheme_slug entries found in manifest.")

        amcs_present = {s.amc for s in self.schemes}
        if amcs_present != set(SUPPORTED_AMCS):
            raise ValueError(
                f"Manifest must cover exactly {sorted(SUPPORTED_AMCS)}, got {sorted(amcs_present)}"
            )

        source_ids = [doc.source_id for doc in self.procedural_and_regulatory_sources]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("Duplicate source_id entries found in procedural_and_regulatory_sources.")

        if not any(doc.use_for_refusal_education for doc in self.procedural_and_regulatory_sources):
            raise ValueError(
                "At least one regulatory source must be flagged with use_for_refusal_education=True."
            )

        return self


def load_sources_manifest(path: Path) -> SourcesManifest:
    """Load and validate sources_manifest.json using Pydantic."""
    raw_data = json.loads(path.read_text(encoding="utf-8"))
    return SourcesManifest.model_validate(raw_data)
