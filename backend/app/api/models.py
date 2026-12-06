"""HTTP request/response models for the multi-thread FAQ API."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

from backend.app.schemas import ResponseType, ValidatedResponse


class SchemeSummary(BaseModel):
    """Compact scheme card for ``GET /api/meta``."""

    scheme_slug: str
    scheme_name: str
    amc: str
    category: str


class HealthResponse(BaseModel):
    """Service health plus corpus inventory."""

    status: str = "ok"
    corpus_chunk_count: int = Field(..., ge=0)
    corpus_snapshot_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")


class MetaResponse(BaseModel):
    """Static UI bootstrap payload."""

    disclaimer: str
    welcome_message: str
    starter_questions: List[str] = Field(..., min_length=3, max_length=3)
    schemes: List[SchemeSummary]


class ThreadCreateResponse(BaseModel):
    """New thread plus welcome/starter payload for empty chat state."""

    thread_id: str
    session_id: str
    title: str
    active_scheme_slug: Optional[str] = None
    active_amc: Optional[str] = None
    created_at: str
    updated_at: str
    welcome_message: str
    starter_questions: List[str] = Field(..., min_length=3, max_length=3)
    disclaimer: str


class ThreadSummary(BaseModel):
    """Sidebar list item."""

    thread_id: str
    title: str
    active_scheme_slug: Optional[str] = None
    active_amc: Optional[str] = None
    created_at: str
    updated_at: str


class ThreadListResponse(BaseModel):
    """Ordered thread list for one anonymous session."""

    threads: List[ThreadSummary]


class MessageOut(BaseModel):
    """Serialized chat bubble."""

    message_id: str
    role: str
    body: str
    citation_url: Optional[str] = None
    citation_label: Optional[str] = None
    last_updated: Optional[str] = None
    response_type: Optional[ResponseType] = None
    created_at: str


class ThreadDetailResponse(BaseModel):
    """Full thread metadata + chronological messages."""

    thread_id: str
    title: str
    active_scheme_slug: Optional[str] = None
    active_amc: Optional[str] = None
    created_at: str
    updated_at: str
    messages: List[MessageOut]


class ChatMessageRequest(BaseModel):
    """User turn payload."""

    message: str = Field(..., min_length=1, max_length=4000)

    @field_validator("message")
    @classmethod
    def _strip_message(cls, value: str) -> str:
        text = (value or "").strip()
        if not text:
            raise ValueError("message must not be blank")
        return text


class ChatMessageResponse(BaseModel):
    """Assistant turn returned to the client (contract-compliant)."""

    thread_id: str
    user_message_id: Optional[str] = None
    assistant_message_id: Optional[str] = None
    body: str
    citation_url: str
    citation_label: Optional[str] = None
    last_updated: str
    response_type: ResponseType
    active_scheme_slug: Optional[str] = None
    active_amc: Optional[str] = None
    title: str
    persisted: bool = True

    @classmethod
    def from_validated(
        cls,
        *,
        thread_id: str,
        title: str,
        response: ValidatedResponse,
        active_scheme_slug: Optional[str],
        active_amc: Optional[str],
        user_message_id: Optional[str] = None,
        assistant_message_id: Optional[str] = None,
        persisted: bool = True,
    ) -> "ChatMessageResponse":
        return cls(
            thread_id=thread_id,
            user_message_id=user_message_id,
            assistant_message_id=assistant_message_id,
            body=response.body,
            citation_url=response.citation_url,
            citation_label=response.citation_label,
            last_updated=response.last_updated,
            response_type=response.response_type,
            active_scheme_slug=active_scheme_slug,
            active_amc=active_amc,
            title=title,
            persisted=persisted,
        )
