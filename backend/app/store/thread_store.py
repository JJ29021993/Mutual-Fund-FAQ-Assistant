"""Async SQLite store for anonymous multi-thread chat sessions.

Tables are created on startup. Per-``thread_id`` ``asyncio.Lock`` values serialize
turns inside one conversation while different threads stay concurrent. A separate
DB lock protects the shared ``aiosqlite`` connection. Raw PII must never be
inserted — callers run Stage 1 before any write of user text.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiosqlite

from backend.app.schemas import ResponseType

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS threads (
    thread_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    title TEXT NOT NULL,
    active_scheme_slug TEXT,
    active_amc TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_threads_session_updated
    ON threads(session_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    message_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    role TEXT NOT NULL,
    body TEXT NOT NULL,
    citation_url TEXT,
    citation_label TEXT,
    last_updated TEXT,
    response_type TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (thread_id) REFERENCES threads(thread_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_messages_thread_created
    ON messages(thread_id, created_at ASC);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class ThreadRecord:
    """Persisted conversation thread metadata."""

    thread_id: str
    session_id: str
    title: str
    active_scheme_slug: Optional[str]
    active_amc: Optional[str]
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class MessageRecord:
    """One persisted chat turn (user or assistant)."""

    message_id: str
    thread_id: str
    role: str
    body: str
    citation_url: Optional[str]
    citation_label: Optional[str]
    last_updated: Optional[str]
    response_type: Optional[str]
    created_at: str


class ThreadStore:
    """Session-scoped ephemeral chat persistence backed by SQLite."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self._conn: Optional[aiosqlite.Connection] = None
        self._db_lock = asyncio.Lock()
        self._thread_locks: Dict[str, asyncio.Lock] = {}
        self._locks_guard = asyncio.Lock()

    @property
    def is_open(self) -> bool:
        return self._conn is not None

    async def initialize(self) -> None:
        """Open the DB, enable WAL, and create tables if missing."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA foreign_keys = ON")
        await self._conn.execute("PRAGMA journal_mode = WAL")
        await self._conn.executescript(_SCHEMA_SQL)
        await self._conn.commit()

    async def close(self) -> None:
        """Close the underlying connection."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("thread_store_not_initialized")
        return self._conn

    async def lock_for_thread(self, thread_id: str) -> asyncio.Lock:
        """Return (creating if needed) the per-thread serialization lock."""
        async with self._locks_guard:
            lock = self._thread_locks.get(thread_id)
            if lock is None:
                lock = asyncio.Lock()
                self._thread_locks[thread_id] = lock
            return lock

    async def create_thread(
        self,
        session_id: str,
        *,
        title: str = "New Chat",
    ) -> ThreadRecord:
        """Insert a new empty thread owned by ``session_id``."""
        now = _utc_now_iso()
        record = ThreadRecord(
            thread_id=str(uuid.uuid4()),
            session_id=session_id,
            title=title.strip() or "New Chat",
            active_scheme_slug=None,
            active_amc=None,
            created_at=now,
            updated_at=now,
        )
        conn = self._require_conn()
        async with self._db_lock:
            await conn.execute(
                """
                INSERT INTO threads (
                    thread_id, session_id, title, active_scheme_slug, active_amc,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.thread_id,
                    record.session_id,
                    record.title,
                    record.active_scheme_slug,
                    record.active_amc,
                    record.created_at,
                    record.updated_at,
                ),
            )
            await conn.commit()
        return record

    async def list_threads(self, session_id: str) -> List[ThreadRecord]:
        """List threads for a session, newest ``updated_at`` first."""
        conn = self._require_conn()
        async with self._db_lock:
            cursor = await conn.execute(
                """
                SELECT thread_id, session_id, title, active_scheme_slug, active_amc,
                       created_at, updated_at
                FROM threads
                WHERE session_id = ?
                ORDER BY updated_at DESC
                """,
                (session_id,),
            )
            rows = await cursor.fetchall()
        return [_row_to_thread(row) for row in rows]

    async def get_thread(
        self,
        session_id: str,
        thread_id: str,
    ) -> Optional[ThreadRecord]:
        """Fetch thread metadata when it belongs to ``session_id``."""
        conn = self._require_conn()
        async with self._db_lock:
            cursor = await conn.execute(
                """
                SELECT thread_id, session_id, title, active_scheme_slug, active_amc,
                       created_at, updated_at
                FROM threads
                WHERE thread_id = ? AND session_id = ?
                """,
                (thread_id, session_id),
            )
            row = await cursor.fetchone()
        return _row_to_thread(row) if row else None

    async def list_messages(self, thread_id: str) -> List[MessageRecord]:
        """Return messages for a thread in chronological order."""
        conn = self._require_conn()
        async with self._db_lock:
            cursor = await conn.execute(
                """
                SELECT message_id, thread_id, role, body, citation_url, citation_label,
                       last_updated, response_type, created_at
                FROM messages
                WHERE thread_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (thread_id,),
            )
            rows = await cursor.fetchall()
        return [_row_to_message(row) for row in rows]

    async def count_user_messages(self, thread_id: str) -> int:
        """Count persisted user-role messages (used for first-turn title)."""
        conn = self._require_conn()
        async with self._db_lock:
            cursor = await conn.execute(
                "SELECT COUNT(*) AS n FROM messages WHERE thread_id = ? AND role = 'user'",
                (thread_id,),
            )
            row = await cursor.fetchone()
        return int(row["n"]) if row else 0

    async def update_thread(
        self,
        thread_id: str,
        *,
        title: Optional[str] = None,
        active_scheme_slug: Optional[str] = None,
        active_amc: Optional[str] = None,
        set_active_scheme: bool = False,
        touch: bool = True,
    ) -> None:
        """Patch thread metadata. Pass ``set_active_scheme=True`` to write scheme fields."""
        conn = self._require_conn()
        fields: List[str] = []
        values: List[Any] = []
        if title is not None:
            fields.append("title = ?")
            values.append(title)
        if set_active_scheme:
            fields.append("active_scheme_slug = ?")
            values.append(active_scheme_slug)
            fields.append("active_amc = ?")
            values.append(active_amc)
        if touch:
            fields.append("updated_at = ?")
            values.append(_utc_now_iso())
        if not fields:
            return
        values.append(thread_id)
        async with self._db_lock:
            await conn.execute(
                f"UPDATE threads SET {', '.join(fields)} WHERE thread_id = ?",
                tuple(values),
            )
            await conn.commit()

    async def append_message(
        self,
        thread_id: str,
        *,
        role: str,
        body: str,
        citation_url: Optional[str] = None,
        citation_label: Optional[str] = None,
        last_updated: Optional[str] = None,
        response_type: Optional[ResponseType | str] = None,
    ) -> MessageRecord:
        """Insert one message and bump the parent thread's ``updated_at``."""
        if role not in {"user", "assistant"}:
            raise ValueError("invalid_message_role")
        now = _utc_now_iso()
        record = MessageRecord(
            message_id=str(uuid.uuid4()),
            thread_id=thread_id,
            role=role,
            body=body,
            citation_url=citation_url,
            citation_label=citation_label,
            last_updated=last_updated,
            response_type=str(response_type) if response_type is not None else None,
            created_at=now,
        )
        conn = self._require_conn()
        async with self._db_lock:
            await conn.execute(
                """
                INSERT INTO messages (
                    message_id, thread_id, role, body, citation_url, citation_label,
                    last_updated, response_type, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.message_id,
                    record.thread_id,
                    record.role,
                    record.body,
                    record.citation_url,
                    record.citation_label,
                    record.last_updated,
                    record.response_type,
                    record.created_at,
                ),
            )
            await conn.execute(
                "UPDATE threads SET updated_at = ? WHERE thread_id = ?",
                (now, thread_id),
            )
            await conn.commit()
        return record

    async def delete_thread(self, session_id: str, thread_id: str) -> bool:
        """Delete a thread and its messages when owned by ``session_id``."""
        conn = self._require_conn()
        async with self._db_lock:
            cursor = await conn.execute(
                "SELECT 1 FROM threads WHERE thread_id = ? AND session_id = ?",
                (thread_id, session_id),
            )
            exists = await cursor.fetchone()
            if not exists:
                return False
            await conn.execute("DELETE FROM messages WHERE thread_id = ?", (thread_id,))
            await conn.execute(
                "DELETE FROM threads WHERE thread_id = ? AND session_id = ?",
                (thread_id, session_id),
            )
            await conn.commit()
        async with self._locks_guard:
            self._thread_locks.pop(thread_id, None)
        return True

    async def body_contains(self, needle: str) -> bool:
        """Return True if any message body contains ``needle`` (test helper)."""
        if not needle:
            return False
        conn = self._require_conn()
        async with self._db_lock:
            cursor = await conn.execute(
                "SELECT 1 FROM messages WHERE instr(body, ?) > 0 LIMIT 1",
                (needle,),
            )
            row = await cursor.fetchone()
        return row is not None

    async def scan_all_text(self) -> str:
        """Concatenate all persisted text fields (test helper for PII audits)."""
        conn = self._require_conn()
        async with self._db_lock:
            cursor = await conn.execute(
                """
                SELECT title, active_scheme_slug, active_amc FROM threads
                """
            )
            thread_rows = await cursor.fetchall()
            cursor = await conn.execute(
                """
                SELECT body, citation_url, citation_label, last_updated, response_type
                FROM messages
                """
            )
            message_rows = await cursor.fetchall()
        parts: List[str] = []
        for row in thread_rows:
            parts.extend(str(v) for v in row if v is not None)
        for row in message_rows:
            parts.extend(str(v) for v in row if v is not None)
        return "\n".join(parts)


def _row_to_thread(row: aiosqlite.Row) -> ThreadRecord:
    return ThreadRecord(
        thread_id=row["thread_id"],
        session_id=row["session_id"],
        title=row["title"],
        active_scheme_slug=row["active_scheme_slug"],
        active_amc=row["active_amc"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_message(row: aiosqlite.Row) -> MessageRecord:
    return MessageRecord(
        message_id=row["message_id"],
        thread_id=row["thread_id"],
        role=row["role"],
        body=row["body"],
        citation_url=row["citation_url"],
        citation_label=row["citation_label"],
        last_updated=row["last_updated"],
        response_type=row["response_type"],
        created_at=row["created_at"],
    )
