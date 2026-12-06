"""Phase 4 exit gates: concurrent thread isolation + zero PII persistence."""

from __future__ import annotations

import asyncio
import re
import uuid
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.config import get_settings
from backend.app.main import create_app
from backend.app.store.thread_store import ThreadStore

# Synthetic fixtures only — never production identifiers.
_SYN_PAN = "ABCPE1234F"
_SYN_AADHAAR = "234567890124"
_SYN_PHONE = "9876543210"

_HDFC_MID = "hdfc-mid-cap-fund-direct-growth"
_QUANTUM_ELSS = "quantum-elss-tax-saver-fund-direct-growth"

_EXIT_LOAD_HINTS = ("exit load", "1%", "15 day", "15-day")
_LOCK_IN_HINTS = ("lock-in", "lock in", "3 year", "3-year")


def _session_id() -> str:
    return str(uuid.uuid4())


@pytest.fixture
async def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """ASGI client with an isolated SQLite file (no shared process DB)."""
    db_path = tmp_path / "threads_test.sqlite3"
    monkeypatch.setenv("SQLITE_DB_PATH", str(db_path))
    get_settings.cache_clear()

    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Lifespan runs when entering the ASGI transport context via first request
        # in httpx>=0.28; force startup by using the app's router lifespan manually.
        async with app.router.lifespan_context(app):
            yield client, app

    get_settings.cache_clear()


async def _create_thread(client: AsyncClient, session_id: str) -> str:
    response = await client.post(
        "/api/threads",
        headers={"X-Session-ID": session_id},
    )
    assert response.status_code == 201, response.text
    data = response.json()
    assert data["thread_id"]
    assert data["disclaimer"]
    assert len(data["starter_questions"]) == 3
    return data["thread_id"]


async def _post_message(
    client: AsyncClient,
    session_id: str,
    thread_id: str,
    message: str,
) -> dict:
    response = await client.post(
        f"/api/threads/{thread_id}/messages",
        headers={"X-Session-ID": session_id},
        json={"message": message},
    )
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.asyncio
async def test_health_and_meta(api_client) -> None:
    client, _app = api_client
    health = await client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["corpus_chunk_count"] >= 150
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", body["corpus_snapshot_date"])

    meta = await client.get("/api/meta")
    assert meta.status_code == 200
    meta_body = meta.json()
    assert meta_body["disclaimer"] == "Facts-only. No investment advice."
    assert len(meta_body["starter_questions"]) == 3
    assert len(meta_body["schemes"]) == 10


@pytest.mark.asyncio
async def test_session_header_must_be_uuid_v4(api_client) -> None:
    client, _app = api_client
    missing = await client.post("/api/threads")
    assert missing.status_code == 400

    bad = await client.post(
        "/api/threads",
        headers={"X-Session-ID": "not-a-uuid"},
    )
    assert bad.status_code == 400

    # UUIDv1-shaped value rejected.
    v1ish = await client.post(
        "/api/threads",
        headers={"X-Session-ID": "6ba7b810-9dad-11d1-80b4-00c04fd430c8"},
    )
    assert v1ish.status_code == 400


@pytest.mark.asyncio
async def test_concurrent_threads_do_not_bleed_active_scheme(api_client) -> None:
    """Exit criterion: Thread A/B coref follow-ups stay scheme-isolated."""
    client, app = api_client
    session_a = _session_id()
    session_b = _session_id()

    thread_a = await _create_thread(client, session_a)
    thread_b = await _create_thread(client, session_b)

    # Seed active schemes concurrently (different threads → no mutual blocking).
    seed_a, seed_b = await asyncio.gather(
        _post_message(
            client,
            session_a,
            thread_a,
            "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
        ),
        _post_message(
            client,
            session_b,
            thread_b,
            "What is the lock-in period for Quantum ELSS Tax Saver Fund Direct Growth?",
        ),
    )
    assert seed_a["response_type"] == "answer"
    assert seed_b["response_type"] == "answer"
    assert seed_a["active_scheme_slug"] == _HDFC_MID
    assert seed_b["active_scheme_slug"] == _QUANTUM_ELSS
    assert seed_a["persisted"] is True
    assert seed_b["persisted"] is True

    # Concurrent pronoun follow-ups must resolve to each thread's own scheme.
    follow_a, follow_b = await asyncio.gather(
        _post_message(client, session_a, thread_a, "What is its exit load?"),
        _post_message(client, session_b, thread_b, "What is its lock-in period?"),
    )

    assert follow_a["response_type"] == "answer"
    assert follow_b["response_type"] == "answer"
    assert follow_a["active_scheme_slug"] == _HDFC_MID
    assert follow_b["active_scheme_slug"] == _QUANTUM_ELSS

    body_a = follow_a["body"].lower()
    body_b = follow_b["body"].lower()

    assert any(h in body_a for h in _EXIT_LOAD_HINTS), follow_a["body"]
    assert "hdfc" in body_a and "mid" in body_a
    assert "quantum" not in body_a
    assert "elss" not in body_a

    assert any(h in body_b for h in _LOCK_IN_HINTS), follow_b["body"]
    assert "quantum" in body_b and "elss" in body_b
    assert "hdfc" not in body_b
    assert "mid cap" not in body_b

    # Persisted thread state still isolated.
    detail_a = await client.get(
        f"/api/threads/{thread_a}",
        headers={"X-Session-ID": session_a},
    )
    detail_b = await client.get(
        f"/api/threads/{thread_b}",
        headers={"X-Session-ID": session_b},
    )
    assert detail_a.json()["active_scheme_slug"] == _HDFC_MID
    assert detail_b.json()["active_scheme_slug"] == _QUANTUM_ELSS
    assert len(detail_a.json()["messages"]) == 4
    assert len(detail_b.json()["messages"]) == 4

    # Cross-session access is denied.
    cross = await client.get(
        f"/api/threads/{thread_a}",
        headers={"X-Session-ID": session_b},
    )
    assert cross.status_code == 404

    store: ThreadStore = app.state.store
    assert store.is_open


@pytest.mark.asyncio
async def test_pii_never_persisted_to_sqlite(api_client) -> None:
    """Exit criterion: PAN/Aadhaar/phone leave 0 matching rows in SQLite."""
    client, app = api_client
    session_id = _session_id()
    thread_id = await _create_thread(client, session_id)

    payloads = [
        f"My PAN is {_SYN_PAN}, what is the TER?",
        f"Aadhaar {_SYN_AADHAAR} please check my folio",
        f"Call me on {_SYN_PHONE} about HDFC Mid Cap",
    ]
    for text in payloads:
        data = await _post_message(client, session_id, thread_id, text)
        assert data["response_type"] == "pii_blocked"
        assert data["persisted"] is False
        assert data["user_message_id"] is None
        assert data["assistant_message_id"] is None

    detail = await client.get(
        f"/api/threads/{thread_id}",
        headers={"X-Session-ID": session_id},
    )
    assert detail.status_code == 200
    assert detail.json()["messages"] == []

    store: ThreadStore = app.state.store
    scanned = await store.scan_all_text()
    for needle in (_SYN_PAN, _SYN_AADHAAR, _SYN_PHONE, "2345 6789 0124"):
        assert needle not in scanned
        assert not await store.body_contains(needle)

    # DB file on disk must also be clean.
    db_path = Path(app.state.settings.sqlite_db_path)
    raw = db_path.read_bytes()
    for needle in (_SYN_PAN, _SYN_AADHAAR, _SYN_PHONE):
        assert needle.encode("utf-8") not in raw


@pytest.mark.asyncio
async def test_delete_thread(api_client) -> None:
    client, _app = api_client
    session_id = _session_id()
    thread_id = await _create_thread(client, session_id)
    await _post_message(
        client,
        session_id,
        thread_id,
        "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
    )
    deleted = await client.delete(
        f"/api/threads/{thread_id}",
        headers={"X-Session-ID": session_id},
    )
    assert deleted.status_code == 204
    missing = await client.get(
        f"/api/threads/{thread_id}",
        headers={"X-Session-ID": session_id},
    )
    assert missing.status_code == 404
