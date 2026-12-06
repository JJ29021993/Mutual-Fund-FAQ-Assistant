"""Shared response schemas used by guardrails and the API layer."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from backend.app.config import is_url_allowed

ResponseType = Literal[
    "answer",
    "refusal",
    "factsheet_redirect",
    "out_of_scope",
    "pii_blocked",
    "clarification",
]


class ValidatedResponse(BaseModel):
    """Contract-compliant assistant response returned to the client."""

    body: str = Field(..., min_length=1, description="1-3 factual sentences; no raw PII.")
    citation_url: str = Field(..., description="Exactly one allowlisted source URL.")
    citation_label: Optional[str] = Field(
        default=None, description="Human-readable citation label for the UI."
    )
    last_updated: str = Field(
        ...,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Snapshot date rendered as 'Last updated from sources: YYYY-MM-DD'.",
    )
    response_type: ResponseType = "answer"

    @field_validator("citation_url")
    @classmethod
    def _citation_must_be_allowlisted(cls, value: str) -> str:
        if not is_url_allowed(value):
            raise ValueError("citation_url must be an HTTPS URL on an allowlisted domain")
        return value.strip()


class PIICheckResult(BaseModel):
    """Outcome of Stage 1 zero-persistence PII scanning."""

    blocked: bool
    pii_types: List[str] = Field(default_factory=list)
    safe_response: Optional[ValidatedResponse] = None
