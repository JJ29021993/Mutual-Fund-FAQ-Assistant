"""Chat message endpoint plus health/meta bootstrap routes."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Dict

from fastapi import APIRouter, Depends, HTTPException

from backend.app.api.deps import get_thread_store, require_session_id
from backend.app.api.models import (
    ChatMessageRequest,
    ChatMessageResponse,
    HealthResponse,
    MetaResponse,
    SchemeSummary,
)
from backend.app.config import (
    DISCLAIMER_TEXT,
    STARTER_QUESTIONS,
    WELCOME_MESSAGE,
    get_settings,
)
from backend.app.manifest_schema import load_sources_manifest
from backend.app.services.chat_pipeline import process_chat_turn
from backend.app.store.thread_store import ThreadStore

router = APIRouter(tags=["chat"])


@lru_cache(maxsize=1)
def _chunk_report() -> Dict[str, Any]:
    path = get_settings().processed_chunks_path.parent / "chunk_report.json"
    if not path.is_file():
        return {"total_chunks": 0, "ok": False}
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _corpus_snapshot_date() -> str:
    manifest = load_sources_manifest(get_settings().sources_manifest_path)
    return manifest.last_reviewed


@lru_cache(maxsize=1)
def _scheme_summaries() -> tuple[SchemeSummary, ...]:
    manifest = load_sources_manifest(get_settings().sources_manifest_path)
    return tuple(
        SchemeSummary(
            scheme_slug=s.scheme_slug,
            scheme_name=s.scheme_name,
            amc=s.amc,
            category=s.category,
        )
        for s in manifest.schemes
    )


@router.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness plus corpus inventory for ops/UI readiness checks."""
    report = _chunk_report()
    chunk_count = int(report.get("total_chunks") or 0)
    # Prefer counting live chunks.jsonl if the report is missing.
    if chunk_count == 0:
        chunks_path: Path = get_settings().processed_chunks_path
        if chunks_path.is_file():
            with chunks_path.open(encoding="utf-8") as handle:
                chunk_count = sum(1 for line in handle if line.strip())
    return HealthResponse(
        status="ok",
        corpus_chunk_count=chunk_count,
        corpus_snapshot_date=_corpus_snapshot_date(),
    )


@router.get("/api/meta", response_model=MetaResponse)
async def meta() -> MetaResponse:
    """Disclaimer, welcome copy, starter questions, and supported schemes."""
    return MetaResponse(
        disclaimer=DISCLAIMER_TEXT,
        welcome_message=WELCOME_MESSAGE,
        starter_questions=list(STARTER_QUESTIONS),
        schemes=list(_scheme_summaries()),
    )


@router.post(
    "/api/threads/{thread_id}/messages",
    response_model=ChatMessageResponse,
)
async def post_message(
    thread_id: str,
    payload: ChatMessageRequest,
    session_id: Annotated[str, Depends(require_session_id)],
    store: Annotated[ThreadStore, Depends(get_thread_store)],
) -> ChatMessageResponse:
    """Process one user turn: PII gate → intent/RAG → validated response.

    PII hits return HTTP 200 with ``response_type="pii_blocked"`` and do **not**
    persist the raw input. Clean turns update ``active_scheme_slug`` for the
    thread and auto-title on the first message.
    """
    try:
        result = await process_chat_turn(
            store,
            session_id=session_id,
            thread_id=thread_id,
            message=payload.message,
        )
    except LookupError:
        raise HTTPException(status_code=404, detail="thread_not_found") from None

    return ChatMessageResponse.from_validated(
        thread_id=thread_id,
        title=result.thread.title,
        response=result.response,
        active_scheme_slug=result.thread.active_scheme_slug,
        active_amc=result.thread.active_amc,
        user_message_id=result.user_message.message_id if result.user_message else None,
        assistant_message_id=(
            result.assistant_message.message_id if result.assistant_message else None
        ),
        persisted=result.persisted,
    )
