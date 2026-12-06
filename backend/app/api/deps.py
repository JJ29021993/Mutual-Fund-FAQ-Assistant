"""FastAPI dependencies: anonymous session validation and store access."""

from __future__ import annotations

import re
import uuid
from typing import Annotated

from fastapi import Header, HTTPException, Request

from backend.app.store.thread_store import ThreadStore

# Strict UUIDv4 (version nibble = 4, variant = 8/9/a/b).
_SESSION_UUID_V4_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
    re.IGNORECASE,
)

SESSION_HEADER = "X-Session-ID"


def is_valid_session_id(value: str) -> bool:
    """Return True when ``value`` is a canonical UUIDv4 string."""
    if not value or not isinstance(value, str):
        return False
    text = value.strip()
    if not _SESSION_UUID_V4_RE.fullmatch(text):
        return False
    try:
        parsed = uuid.UUID(text, version=4)
    except ValueError:
        return False
    return str(parsed) == text.lower()


def require_session_id(
    x_session_id: Annotated[str | None, Header(alias=SESSION_HEADER)] = None,
) -> str:
    """Validate the anonymous ``X-Session-ID`` header (UUIDv4 only)."""
    if x_session_id is None or not is_valid_session_id(x_session_id):
        raise HTTPException(
            status_code=400,
            detail="X-Session-ID must be a valid UUIDv4",
        )
    return x_session_id.strip().lower()


def get_thread_store(request: Request) -> ThreadStore:
    """Return the process-wide ThreadStore from app state."""
    store = getattr(request.app.state, "store", None)
    if store is None or not isinstance(store, ThreadStore):
        raise HTTPException(status_code=503, detail="thread_store_unavailable")
    return store
