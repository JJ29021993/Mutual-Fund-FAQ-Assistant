"""Multi-thread CRUD endpoints scoped by anonymous ``X-Session-ID``."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status

from backend.app.api.deps import get_thread_store, require_session_id
from backend.app.api.models import (
    MessageOut,
    ThreadCreateResponse,
    ThreadDetailResponse,
    ThreadListResponse,
    ThreadSummary,
)
from backend.app.config import DISCLAIMER_TEXT, STARTER_QUESTIONS, WELCOME_MESSAGE
from backend.app.store.thread_store import ThreadStore

router = APIRouter(prefix="/api/threads", tags=["threads"])


@router.post("", response_model=ThreadCreateResponse, status_code=status.HTTP_201_CREATED)
async def create_thread(
    session_id: Annotated[str, Depends(require_session_id)],
    store: Annotated[ThreadStore, Depends(get_thread_store)],
) -> ThreadCreateResponse:
    """Create a new isolated conversation thread for this anonymous session."""
    thread = await store.create_thread(session_id)
    return ThreadCreateResponse(
        thread_id=thread.thread_id,
        session_id=thread.session_id,
        title=thread.title,
        active_scheme_slug=thread.active_scheme_slug,
        active_amc=thread.active_amc,
        created_at=thread.created_at,
        updated_at=thread.updated_at,
        welcome_message=WELCOME_MESSAGE,
        starter_questions=list(STARTER_QUESTIONS),
        disclaimer=DISCLAIMER_TEXT,
    )


@router.get("", response_model=ThreadListResponse)
async def list_threads(
    session_id: Annotated[str, Depends(require_session_id)],
    store: Annotated[ThreadStore, Depends(get_thread_store)],
) -> ThreadListResponse:
    """List threads for ``X-Session-ID``, newest first."""
    threads = await store.list_threads(session_id)
    return ThreadListResponse(
        threads=[
            ThreadSummary(
                thread_id=t.thread_id,
                title=t.title,
                active_scheme_slug=t.active_scheme_slug,
                active_amc=t.active_amc,
                created_at=t.created_at,
                updated_at=t.updated_at,
            )
            for t in threads
        ]
    )


@router.get("/{thread_id}", response_model=ThreadDetailResponse)
async def get_thread(
    thread_id: str,
    session_id: Annotated[str, Depends(require_session_id)],
    store: Annotated[ThreadStore, Depends(get_thread_store)],
) -> ThreadDetailResponse:
    """Return full message history for a session-owned thread."""
    thread = await store.get_thread(session_id, thread_id)
    if thread is None:
        raise HTTPException(status_code=404, detail="thread_not_found")
    messages = await store.list_messages(thread_id)
    return ThreadDetailResponse(
        thread_id=thread.thread_id,
        title=thread.title,
        active_scheme_slug=thread.active_scheme_slug,
        active_amc=thread.active_amc,
        created_at=thread.created_at,
        updated_at=thread.updated_at,
        messages=[
            MessageOut(
                message_id=m.message_id,
                role=m.role,
                body=m.body,
                citation_url=m.citation_url,
                citation_label=m.citation_label,
                last_updated=m.last_updated,
                response_type=m.response_type,  # type: ignore[arg-type]
                created_at=m.created_at,
            )
            for m in messages
        ],
    )


@router.delete("/{thread_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_thread(
    thread_id: str,
    session_id: Annotated[str, Depends(require_session_id)],
    store: Annotated[ThreadStore, Depends(get_thread_store)],
) -> Response:
    """Delete a thread and all of its messages."""
    deleted = await store.delete_thread(session_id, thread_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="thread_not_found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
