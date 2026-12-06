"""FastAPI entry point: CORS, lifespan store init, and safe request logging."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator, Callable

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

from backend.app.api.deps import SESSION_HEADER
from backend.app.api.routes_chat import router as chat_router
from backend.app.api.routes_threads import router as threads_router
from backend.app.config import DISCLAIMER_TEXT, get_settings
from backend.app.store.thread_store import ThreadStore

logger = logging.getLogger("api")


class SafeRequestLogMiddleware(BaseHTTPMiddleware):
    """Log method/path/status/timing — never raw request bodies (PII risk)."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        started = time.perf_counter()
        session_header = request.headers.get(SESSION_HEADER, "")
        session_prefix = session_header[:8] if session_header else "-"
        try:
            response = await call_next(request)
        except Exception:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            logger.exception(
                "request_failed method=%s path=%s session=%s elapsed_ms=%.1f",
                request.method,
                request.url.path,
                session_prefix,
                elapsed_ms,
            )
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        logger.info(
            "request method=%s path=%s status=%s session=%s elapsed_ms=%.1f",
            request.method,
            request.url.path,
            response.status_code,
            session_prefix,
            elapsed_ms,
        )
        return response


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    logging.getLogger().setLevel(settings.log_level.upper())
    store = ThreadStore(settings.sqlite_db_path)
    await store.initialize()
    app.state.store = store
    app.state.settings = settings
    logger.info(
        "startup disclaimer=%r sqlite=%s",
        DISCLAIMER_TEXT,
        settings.sqlite_db_path,
    )
    try:
        yield
    finally:
        await store.close()
        logger.info("shutdown complete")


def create_app() -> FastAPI:
    """Application factory (used by uvicorn and tests)."""
    settings = get_settings()
    app = FastAPI(
        title="Mutual Fund FAQ Assistant",
        description=DISCLAIMER_TEXT,
        version="0.4.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[SESSION_HEADER],
    )
    app.add_middleware(SafeRequestLogMiddleware)
    app.include_router(threads_router)
    app.include_router(chat_router)
    return app


app = create_app()
