"""Grounded LLM generator: synthesize answers from single-source context.

Default client: Groq ``openai/gpt-oss-120b`` via the OpenAI-compatible endpoint
(``temperature=0.0``). Calls are sized for Groq free-tier limits:

* 30 requests/minute, 1 000 requests/day
* 8 000 tokens/minute, 200 000 tokens/day

So we keep a short system prompt, select only necessary context snippets,
cap completion at ``GENERATOR_MAX_TOKENS``, and short-circuit (no LLM) for
empty retrieval and clear single-attribute fact-card answers.

Raw drafts always pass through Stage 3 ``validate_output`` with the
consolidator's ``source_url`` and ``last_updated``. The completion function is
injectable so unit tests never hit the network.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Callable, List, Optional, Sequence

from pydantic import BaseModel, Field

from backend.app.config import MAX_RESPONSE_SENTENCES, Settings, get_settings
from backend.app.guardrails.output_validator import validate_output
from backend.app.guardrails.refusal_templates import advisory_refusal
from backend.app.manifest_schema import SourcesManifest, load_sources_manifest
from backend.app.rag.hybrid_retriever import RetrievalResult, RetrievedChunk
from backend.app.schemas import ValidatedResponse

logger = logging.getLogger("generator")

GENERATOR_TEMPERATURE: float = 0.0
# ≤3 short sentences; 256 was oversized vs Groq 8K TPM.
GENERATOR_MAX_TOKENS: int = 128
# ~300 tokens of context (chars / 4 heuristic) — leave headroom for system+query+out.
MAX_CONTEXT_CHARS: int = 1200
# Soft budget used by tests / smoke to assert we stay near the TPM plan.
TARGET_PROMPT_TOKEN_BUDGET: int = 320

_SYSTEM_PROMPT = (
    "Facts-only mutual-fund FAQ helper (HDFC & Quantum Direct Growth + MF procedures).\n"
    f"Answer ONLY from CONTEXT. At most {MAX_RESPONSE_SENTENCES} short plain sentences.\n"
    "No advice, comparisons, returns/CAGR/XIRR, URLs, Source lines, or Last-updated footers.\n"
    "Prefer atomic fact-card wording; never invent numbers or conditions.\n"
    "If CONTEXT lacks the answer, say so in 1–2 sentences and point the user to the official source."
)

_DOC_TYPE_PRIORITY = {
    "scheme_fact": 0,
    "regulatory": 1,
    "procedural": 2,
    "scheme_profile": 3,
}

_NO_CONTEXT_BODY = (
    "The requested detail is not present in the verified corpus for this assistant. "
    "Please consult the cited official source for the latest published information."
)

_OVERVIEW_RE = re.compile(
    r"\b(?:tell me about|overview|key facts|summary|about the fund)\b",
    re.IGNORECASE,
)

# complete(system, user, temperature, max_tokens) -> draft text
CompleteFn = Callable[[str, str, float, int], str]


class GenerationResult(BaseModel):
    """Outcome of grounded generation, including the validated contract response."""

    response: ValidatedResponse
    draft: str = ""
    reason: str = Field(..., min_length=1)
    used_llm: bool = False


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (≈ words × 1.3). Used for budgets/tests, not billing."""
    words = len((text or "").split())
    return max(1, int(words * 1.3)) if words else 0


_LOCK_IN_CATEGORIES = frozenset({"elss_lock_in", "lock_in_period"})


def _is_single_attribute_query(categories: Sequence[str]) -> bool:
    """True for one fact category, or the ELSS/generic lock-in pair only."""
    cats = [c for c in categories if c]
    if len(cats) == 1:
        return True
    return len(cats) > 1 and set(cats) <= _LOCK_IN_CATEGORIES


def select_context_chunks(
    chunks: Sequence[RetrievedChunk],
    *,
    detected_fact_categories: Sequence[str] | None = None,
    query: str = "",
    max_chunks: int = 3,
) -> List[RetrievedChunk]:
    """Keep only the snippets needed for the LLM / echo path.

    Single-attribute FAQs drop unrelated sibling chunks from the consolidator
    so we do not spend Groq prompt tokens on noise.
    """
    if not chunks:
        return []

    categories = [c for c in (detected_fact_categories or []) if c]
    overview = bool(_OVERVIEW_RE.search(query or ""))

    selected: List[RetrievedChunk]
    if _is_single_attribute_query(categories) and not overview:
        targets = set(categories)
        if targets <= _LOCK_IN_CATEGORIES:
            targets = set(_LOCK_IN_CATEGORIES)
        matched = [
            c
            for c in chunks
            if (c.fact_category or "") in targets
        ]
        selected = matched or list(chunks)
    elif overview:
        # Prefer profile + any high-score facts already in the set.
        profiles = [c for c in chunks if c.doc_type == "scheme_profile"]
        others = [c for c in chunks if c.doc_type != "scheme_profile"]
        selected = profiles + others
    else:
        selected = list(chunks)

    ordered = sorted(
        selected,
        key=lambda c: (
            _DOC_TYPE_PRIORITY.get(c.doc_type, 9),
            -c.fused_score,
            c.chunk_id,
        ),
    )
    return ordered[: max(1, max_chunks)]


def format_context_snippets(
    chunks: Sequence[RetrievedChunk],
    *,
    max_chars: int = MAX_CONTEXT_CHARS,
) -> str:
    """Render retrieved chunks for the user message (compact, fact cards first)."""
    blocks: List[str] = []
    used = 0
    for index, chunk in enumerate(chunks, start=1):
        label = chunk.fact_category or chunk.doc_type or "chunk"
        body = (chunk.text or "").strip()
        if not body:
            continue
        header = f"[{index}] {label}"
        if chunk.as_of:
            header = f"{header} as_of={chunk.as_of}"
        block = f"{header}\n{body}"
        # Reserve separators between blocks.
        extra = 2 if blocks else 0
        remaining = max_chars - used - extra
        if remaining <= 40:
            break
        if len(block) > remaining:
            block = block[: max(0, remaining - 1)].rstrip() + "…"
        blocks.append(block)
        used += len(block) + extra
    return "\n\n".join(blocks)


def build_user_prompt(
    query: str,
    chunks: Sequence[RetrievedChunk],
    *,
    max_chars: int = MAX_CONTEXT_CHARS,
) -> str:
    """Assemble a compact user message: question + labelled CONTEXT."""
    context = format_context_snippets(chunks, max_chars=max_chars)
    return (
        f"Q: {(query or '').strip()}\n"
        f"CONTEXT:\n{context}\n"
        "Answer from CONTEXT only."
    )


def should_echo_fact_card(
    query: str,
    chunks: Sequence[RetrievedChunk],
    *,
    detected_fact_categories: Sequence[str] | None = None,
) -> bool:
    """True when the top selected chunk can be returned without an LLM call."""
    if not chunks:
        return False
    if _OVERVIEW_RE.search(query or ""):
        return False
    categories = [c for c in (detected_fact_categories or []) if c]
    if not _is_single_attribute_query(categories):
        return False
    top = chunks[0]
    if top.doc_type not in {"scheme_fact", "procedural", "regulatory"}:
        return False
    if not (top.text or "").strip():
        return False
    fact = top.fact_category or ""
    targets = set(categories)
    if targets <= _LOCK_IN_CATEGORIES:
        return fact in _LOCK_IN_CATEGORIES
    return fact == categories[0]


def _provider_has_key(settings: Settings) -> bool:
    if settings.llm_provider == "groq":
        return bool(settings.groq_api_key.strip())
    if settings.llm_provider == "openai":
        return bool(settings.openai_api_key.strip())
    return bool(settings.gemini_api_key.strip())


def _citation_label(chunks: Sequence[RetrievedChunk]) -> str:
    top = chunks[0]
    authority = (top.source_authority or "").strip().lower()
    authority_label = {
        "amc": "AMC",
        "amfi": "AMFI",
        "sebi": "SEBI",
        "mfcentral": "MF Central",
        "groww": "Groww",
    }.get(authority, authority.upper() or "Official source")
    if top.scheme_name:
        return f"{top.scheme_name} ({authority_label})"
    if top.amc:
        return f"{top.amc} ({authority_label})"
    return authority_label


def _manifest() -> SourcesManifest:
    return load_sources_manifest(get_settings().sources_manifest_path)


def _education_citation() -> tuple[str, str]:
    for doc in _manifest().procedural_and_regulatory_sources:
        if doc.use_for_refusal_education and doc.authority == "AMFI":
            return str(doc.source_url), doc.title
    for doc in _manifest().procedural_and_regulatory_sources:
        if doc.use_for_refusal_education:
            return str(doc.source_url), doc.title
    raise RuntimeError("missing_refusal_education_source")


def _fallback_source(
    *,
    scheme_slug: Optional[str],
    last_updated: Optional[str],
) -> tuple[str, str, str]:
    """Return (source_url, citation_label, last_updated) when retrieval is empty."""
    manifest = _manifest()
    snapshot = last_updated or manifest.last_reviewed
    if scheme_slug:
        for scheme in manifest.schemes:
            if scheme.scheme_slug == scheme_slug:
                return (
                    str(scheme.reference_groww_url),
                    f"{scheme.scheme_name} (Groww)",
                    snapshot,
                )
    url, label = _education_citation()
    return url, label, snapshot


def _no_context_response(
    *,
    scheme_slug: Optional[str],
    last_updated: Optional[str],
) -> ValidatedResponse:
    source_url, citation_label, snapshot = _fallback_source(
        scheme_slug=scheme_slug, last_updated=last_updated
    )
    return validate_output(
        _NO_CONTEXT_BODY,
        source_url=source_url,
        last_updated=snapshot,
        citation_label=citation_label,
        response_type="answer",
    )


def _validated_from_draft(
    draft: str,
    chunks: Sequence[RetrievedChunk],
    *,
    source_url: str,
    last_updated: str,
) -> ValidatedResponse:
    return validate_output(
        draft,
        source_url=source_url,
        last_updated=last_updated,
        citation_label=_citation_label(chunks),
        response_type="answer",
    )


def prompt_token_estimate(system: str, user: str, *, max_tokens: int = GENERATOR_MAX_TOKENS) -> int:
    """Reserved tokens for one generation call (prompt estimate + completion cap)."""
    return estimate_tokens(system) + estimate_tokens(user) + max_tokens


def _complete_openai_compatible(
    *,
    api_key: str,
    base_url: Optional[str],
    model: str,
    system: str,
    user: str,
    temperature: float,
    max_tokens: int,
) -> str:
    from openai import OpenAI

    client_kwargs = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("empty_llm_response")
    return content.strip()


def _complete_gemini(
    settings: Settings,
    *,
    system: str,
    user: str,
    temperature: float,
    max_tokens: int,
) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.gemini_api_key)
    response = client.models.generate_content(
        model=settings.llm_model,
        contents=user,
        config=types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            system_instruction=system,
        ),
    )
    text = getattr(response, "text", None)
    if not text:
        raise RuntimeError("empty_llm_response")
    return text.strip()


class GroundedGenerator:
    """Single-source grounded synthesizer. ``complete`` is injectable for tests."""

    def __init__(
        self,
        complete: Optional[CompleteFn] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self._complete = complete
        self._settings = settings

    def generate(
        self,
        query: str,
        retrieval: RetrievalResult,
        *,
        temperature: float = GENERATOR_TEMPERATURE,
        max_tokens: int = GENERATOR_MAX_TOKENS,
    ) -> GenerationResult:
        """Generate a contract-validated answer from ``retrieval`` chunks."""
        text = (query or "").strip()
        if not text:
            response = _no_context_response(
                scheme_slug=retrieval.scheme_slug,
                last_updated=retrieval.last_updated,
            )
            return GenerationResult(
                response=response, draft="", reason="empty_query", used_llm=False
            )

        if not retrieval.chunks or not retrieval.source_url or not retrieval.last_updated:
            response = _no_context_response(
                scheme_slug=retrieval.scheme_slug,
                last_updated=retrieval.last_updated,
            )
            reason = retrieval.reason if retrieval.reason != "ok" else "no_context"
            return GenerationResult(
                response=response, draft="", reason=reason, used_llm=False
            )

        selected = select_context_chunks(
            retrieval.chunks,
            detected_fact_categories=retrieval.detected_fact_categories,
            query=text,
        )
        if not selected:
            response = _no_context_response(
                scheme_slug=retrieval.scheme_slug,
                last_updated=retrieval.last_updated,
            )
            return GenerationResult(
                response=response, draft="", reason="no_context", used_llm=False
            )

        # Zero-token path: echo a matching atomic / procedural card.
        if should_echo_fact_card(
            text,
            selected,
            detected_fact_categories=retrieval.detected_fact_categories,
        ):
            draft = selected[0].text.strip()
            response = _validated_from_draft(
                draft,
                selected,
                source_url=retrieval.source_url,
                last_updated=retrieval.last_updated,
            )
            return GenerationResult(
                response=response,
                draft=draft,
                reason="fact_card_echo",
                used_llm=False,
            )

        user_prompt = build_user_prompt(text, selected)
        complete = self._complete or self._live_complete
        try:
            draft = complete(
                _SYSTEM_PROMPT, user_prompt, temperature, max_tokens
            )
        except Exception as exc:
            # Log only the exception type — never attach query or provider payloads.
            logger.warning("grounded_generation_failed error=%s", type(exc).__name__)
            fallback = advisory_refusal(last_updated=retrieval.last_updated)
            return GenerationResult(
                response=fallback,
                draft="",
                reason="llm_unavailable",
                used_llm=False,
            )

        response = _validated_from_draft(
            draft,
            selected,
            source_url=retrieval.source_url,
            last_updated=retrieval.last_updated,
        )
        return GenerationResult(
            response=response,
            draft=draft,
            reason="ok",
            used_llm=True,
        )

    def _live_complete(
        self,
        system: str,
        user: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        settings = self._settings or get_settings()
        if not _provider_has_key(settings):
            raise RuntimeError("llm_unavailable")
        if settings.llm_provider == "groq":
            return _complete_openai_compatible(
                api_key=settings.groq_api_key,
                base_url=settings.groq_base_url,
                model=settings.llm_model,
                system=system,
                user=user,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        if settings.llm_provider == "openai":
            return _complete_openai_compatible(
                api_key=settings.openai_api_key,
                base_url=None,
                model=settings.llm_model,
                system=system,
                user=user,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        return _complete_gemini(
            settings,
            system=system,
            user=user,
            temperature=temperature,
            max_tokens=max_tokens,
        )


def generate_grounded_answer(
    query: str,
    retrieval: RetrievalResult,
    *,
    complete: Optional[CompleteFn] = None,
    settings: Optional[Settings] = None,
) -> GenerationResult:
    """Convenience wrapper around :class:`GroundedGenerator`."""
    return GroundedGenerator(complete=complete, settings=settings).generate(
        query, retrieval
    )


@lru_cache(maxsize=1)
def get_grounded_generator() -> GroundedGenerator:
    """Process-wide cached generator using the configured LLM provider."""
    return GroundedGenerator()
