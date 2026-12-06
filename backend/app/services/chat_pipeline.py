"""Orchestrate Stage 1–3 guardrails + RAG for one chat turn.

PII-blocked inputs return a privacy notice without writing the raw user text
to SQLite or logs. Clean turns update per-thread ``active_scheme_slug`` so
follow-up pronouns resolve inside that thread only.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

from backend.app.guardrails.intent_router import Intent, classify_intent
from backend.app.guardrails.pii_filter import check_pii
from backend.app.guardrails.refusal_templates import template_for_intent
from backend.app.rag.generator import generate_grounded_answer
from backend.app.rag.hybrid_retriever import get_hybrid_retriever
from backend.app.rag.scheme_resolver import resolve_scheme
from backend.app.schemas import ValidatedResponse
from backend.app.store.thread_store import MessageRecord, ThreadRecord, ThreadStore

logger = logging.getLogger("chat_pipeline")

_TITLE_MAX_LEN = 64
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class ChatTurnResult:
    """Outcome of processing one user message inside a thread."""

    response: ValidatedResponse
    thread: ThreadRecord
    user_message: Optional[MessageRecord]
    assistant_message: Optional[MessageRecord]
    persisted: bool


def _safe_title_from_query(query: str, scheme_name: Optional[str]) -> str:
    """Build a short sidebar title without copying suspicious long digit runs."""
    if scheme_name:
        base = scheme_name
    else:
        base = _WHITESPACE_RE.sub(" ", query).strip()
    if len(base) > _TITLE_MAX_LEN:
        base = base[: _TITLE_MAX_LEN - 1].rstrip() + "…"
    return base or "New Chat"


async def process_chat_turn(
    store: ThreadStore,
    *,
    session_id: str,
    thread_id: str,
    message: str,
) -> ChatTurnResult:
    """Run the full per-turn pipeline under the thread's serialization lock."""
    lock = await store.lock_for_thread(thread_id)
    async with lock:
        thread = await store.get_thread(session_id, thread_id)
        if thread is None:
            raise LookupError("thread_not_found")

        # Stage 1 — never log or persist raw text when PII is detected.
        pii = check_pii(message)
        if pii.blocked:
            assert pii.safe_response is not None
            logger.info(
                "pii_blocked thread_id=%s pii_types=%s",
                thread_id,
                ",".join(pii.pii_types),
            )
            return ChatTurnResult(
                response=pii.safe_response,
                thread=thread,
                user_message=None,
                assistant_message=None,
                persisted=False,
            )

        resolution = resolve_scheme(
            message,
            active_scheme_slug=thread.active_scheme_slug,
        )

        if resolution.status == "ambiguous" and resolution.clarification is not None:
            return await _persist_clean_turn(
                store,
                thread=thread,
                user_text=message,
                response=resolution.clarification,
                next_scheme_slug=None,
                next_amc=None,
                update_scheme=False,
            )

        intent = classify_intent(resolution.rewritten_query or message)

        if intent.intent in {
            Intent.ADVISORY_OR_OPINION,
            Intent.PERFORMANCE_RETURNS,
            Intent.OUT_OF_SCOPE,
        }:
            response = template_for_intent(
                intent.intent,
                scheme_slug=resolution.scheme_slug or thread.active_scheme_slug,
                amc=resolution.amc or thread.active_amc,
            )
            update_scheme = resolution.scheme_slug is not None
            return await _persist_clean_turn(
                store,
                thread=thread,
                user_text=message,
                response=response,
                next_scheme_slug=resolution.scheme_slug,
                next_amc=resolution.amc,
                update_scheme=update_scheme,
            )

        # FACTUAL_SCHEME / PROCEDURAL_OPS → hybrid retrieve + grounded generate.
        retrieval_query = resolution.rewritten_query or message
        scheme_slug = resolution.scheme_slug or thread.active_scheme_slug
        retrieval = get_hybrid_retriever().retrieve(
            retrieval_query,
            scheme_slug=scheme_slug,
        )
        generation = generate_grounded_answer(retrieval_query, retrieval)
        response = generation.response

        update_scheme = resolution.scheme_slug is not None
        return await _persist_clean_turn(
            store,
            thread=thread,
            user_text=message,
            response=response,
            next_scheme_slug=resolution.scheme_slug,
            next_amc=resolution.amc,
            update_scheme=update_scheme,
        )


async def _persist_clean_turn(
    store: ThreadStore,
    *,
    thread: ThreadRecord,
    user_text: str,
    response: ValidatedResponse,
    next_scheme_slug: Optional[str],
    next_amc: Optional[str],
    update_scheme: bool,
) -> ChatTurnResult:
    """Write the clean user+assistant pair and optionally refresh active scheme."""
    prior_user_count = await store.count_user_messages(thread.thread_id)
    user_msg = await store.append_message(
        thread.thread_id,
        role="user",
        body=user_text,
    )
    assistant_msg = await store.append_message(
        thread.thread_id,
        role="assistant",
        body=response.body,
        citation_url=response.citation_url,
        citation_label=response.citation_label,
        last_updated=response.last_updated,
        response_type=response.response_type,
    )

    new_title: Optional[str] = None
    if prior_user_count == 0 and thread.title == "New Chat":
        scheme_name: Optional[str] = None
        if next_scheme_slug:
            from backend.app.rag.scheme_resolver import get_scheme_resolver_manifest

            for scheme in get_scheme_resolver_manifest().schemes:
                if scheme.scheme_slug == next_scheme_slug:
                    scheme_name = scheme.scheme_name
                    break
        new_title = _safe_title_from_query(user_text, scheme_name)

    active_slug = next_scheme_slug if update_scheme else thread.active_scheme_slug
    active_amc = next_amc if update_scheme else thread.active_amc

    await store.update_thread(
        thread.thread_id,
        title=new_title,
        active_scheme_slug=active_slug,
        active_amc=active_amc,
        set_active_scheme=update_scheme,
        touch=True,
    )

    refreshed = await store.get_thread(thread.session_id, thread.thread_id)
    assert refreshed is not None
    return ChatTurnResult(
        response=response,
        thread=refreshed,
        user_message=user_msg,
        assistant_message=assistant_msg,
        persisted=True,
    )
