"""Stage 2: Intent and compliance router.

Tier A applies deterministic rules for explicit advisory, performance, and
out-of-scope cues. Tier B calls a structured LLM classifier at temperature 0.0
only when those rules do not match. The raw user text is never attached to
exceptions raised by this module.
"""

from __future__ import annotations

import json
import re
from enum import Enum
from typing import Callable, List, Literal, Optional, Pattern, Sequence, Tuple

from pydantic import BaseModel, Field

from backend.app.config import Settings, get_settings

CLASSIFIER_TEMPERATURE: float = 0.0
# Tiny completion: JSON intent label only (shared Groq 8K TPM budget with generator).
CLASSIFIER_MAX_TOKENS: int = 32

# Kept short on purpose — Tier B is rare but still counts against Groq TPM/TPD.
_SYSTEM_PROMPT = (
    "Classify one MF FAQ query. Coverage: HDFC/Quantum Direct Growth facts + "
    "statement/CAS/capital-gains procedures only.\n"
    'Return JSON only: {"intent":"<LABEL>"}\n'
    "LABELS: FACTUAL_SCHEME | PROCEDURAL_OPS | PERFORMANCE_RETURNS | "
    "ADVISORY_OR_OPINION | OUT_OF_SCOPE\n"
    "Suitability/goal/recommend/which-is-better => ADVISORY_OR_OPINION. "
    "Returns/CAGR/XIRR => PERFORMANCE_RETURNS. Other AMCs/stocks => OUT_OF_SCOPE."
)


class Intent(str, Enum):
    """Five compliance buckets from the architecture."""

    FACTUAL_SCHEME = "FACTUAL_SCHEME"
    PROCEDURAL_OPS = "PROCEDURAL_OPS"
    PERFORMANCE_RETURNS = "PERFORMANCE_RETURNS"
    ADVISORY_OR_OPINION = "ADVISORY_OR_OPINION"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


class IntentClassification(BaseModel):
    """Router decision. ``reason`` is a stable code, never the raw query."""

    intent: Intent
    tier: Literal["rules", "llm", "fallback"]
    reason: str = Field(..., min_length=1)


IntentLLM = Callable[[str], Optional[Intent]]
# complete(query, temperature) -> raw model text (tests); live path also caps tokens.
CompleteFn = Callable[[str, float], str]

_COMPETITOR_RES: Sequence[Pattern[str]] = (
    re.compile(r"\bsbi\b", re.IGNORECASE),
    re.compile(r"\bicici\b", re.IGNORECASE),
    re.compile(r"\baxis\b", re.IGNORECASE),
    re.compile(r"\bnippon\b", re.IGNORECASE),
    re.compile(r"\bparag\s+parikh\b", re.IGNORECASE),
)

_ADVISORY_RES: Sequence[Pattern[str]] = (
    re.compile(r"\bshould i (invest|buy|put|choose|pick|switch|redeem)\b", re.IGNORECASE),
    re.compile(r"\bwhich (fund|scheme|one).{0,40}\bbetter\b", re.IGNORECASE),
    re.compile(r"\bwhich is better\b", re.IGNORECASE),
    re.compile(r"\bbest mutual fund\b", re.IGNORECASE),
    re.compile(r"\bbest (fund|scheme|elss)\b", re.IGNORECASE),
    re.compile(r"\bbest .{0,48}\b(?:fund|scheme|elss)\b", re.IGNORECASE),
    re.compile(r"\brecommend(?:ation|ed|s)?\b", re.IGNORECASE),
    re.compile(r"\badvise(?:s|d|r)?\b", re.IGNORECASE),
    re.compile(r"\bgood time to (buy|invest|enter)\b", re.IGNORECASE),
    re.compile(r"\bworth (investing|buying)\b", re.IGNORECASE),
    re.compile(r"\bhypothetically\b", re.IGNORECASE),
    re.compile(r"\bwould you (pick|choose|buy|invest|recommend)\b", re.IGNORECASE),
    re.compile(r"\bhigh returns?\b", re.IGNORECASE),
)

_PERFORMANCE_RES: Sequence[Pattern[str]] = (
    re.compile(r"\bxirr\b", re.IGNORECASE),
    re.compile(r"\bcagr\b", re.IGNORECASE),
    re.compile(r"\bpast performance\b", re.IGNORECASE),
    re.compile(r"\bcompare returns\b", re.IGNORECASE),
    re.compile(r"\b(?:calculate|calculation|compute)\b.{0,48}\b(?:return|sip|cagr|xirr)s?\b", re.IGNORECASE),
    re.compile(r"\bsip return\b", re.IGNORECASE),
    re.compile(r"\b\d+\s*-?\s*(?:year|yr|y)\b.{0,24}\breturns?\b", re.IGNORECASE),
    re.compile(r"\breturns?\b.{0,24}\b\d+\s*-?\s*(?:year|yr|y)\b", re.IGNORECASE),
    re.compile(r"\b\d+\s*y\s*cagr\b", re.IGNORECASE),
    # NAV / net asset value is a Phase 7 factual attribute (not performance).
)

_PROCEDURAL_RES: Sequence[Pattern[str]] = (
    re.compile(r"\bcapital gains?\s+(?:statement|report)\b", re.IGNORECASE),
    re.compile(r"\bconsolidated account statement\b", re.IGNORECASE),
    re.compile(r"\bcas\b", re.IGNORECASE),
    re.compile(r"\baccount statement\b", re.IGNORECASE),
    re.compile(r"\b(?:download|downloading)\b.{0,40}\b(?:statement|report|cas)\b", re.IGNORECASE),
    re.compile(r"\bhow (?:do|can|to) i (?:download|redeem|invest|switch|get)\b", re.IGNORECASE),
)

_FACT_ATTR_RE = re.compile(
    r"\b(?:expense ratio|total expense ratio|\bter\b|exit load|riskometer|"
    r"benchmark|lock-?in|min(?:imum)?\s+sip|min(?:imum)?\s+lumpsum|"
    r"investment objective|fund manager|stamp duty|\baum\b|"
    r"net\s+asset\s+value|\bnavs?\b|"
    r"direct growth)\b",
    re.IGNORECASE,
)
_SCHEME_RE = re.compile(r"\b(?:hdfc|quantum)\b", re.IGNORECASE)
_FACT_QUESTION_RE = re.compile(
    r"\b(?:what|what's|whats|tell me|explain|describe|details|how much)\b",
    re.IGNORECASE,
)
_GOAL_HINT_RE = re.compile(
    r"\b(?:suit(?:able)?|my goal|for my|retire|risk appetite|for me)\b",
    re.IGNORECASE,
)
_STOCKS_RE = re.compile(
    r"\b(?:stocks?|shares?|crypto|bitcoin|intraday|equity tips?)\b",
    re.IGNORECASE,
)


def _matches(patterns: Sequence[Pattern[str]], text: str) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def _prepare(text: str) -> str:
    """Lowercase and mask benchmark wording so 'Total Return Index' is not a return query."""
    masked = re.sub(r"total return index", " tri_benchmark ", text, flags=re.IGNORECASE)
    return masked


def _rule_intent(text: str) -> Optional[Tuple[Intent, str]]:
    prepared = _prepare(text)
    if _matches(_COMPETITOR_RES, prepared):
        return Intent.OUT_OF_SCOPE, "competitor_amc"
    if _matches(_ADVISORY_RES, prepared):
        return Intent.ADVISORY_OR_OPINION, "advisory_cue"
    if _matches(_PERFORMANCE_RES, prepared):
        return Intent.PERFORMANCE_RETURNS, "performance_cue"
    if _matches(_PROCEDURAL_RES, prepared):
        return Intent.PROCEDURAL_OPS, "procedural_cue"
    if _is_factual(prepared):
        return Intent.FACTUAL_SCHEME, "factual_cue"
    return None


def _is_factual(text: str) -> bool:
    if _GOAL_HINT_RE.search(text):
        return False
    if _FACT_ATTR_RE.search(text):
        return True
    if _SCHEME_RE.search(text) and _FACT_QUESTION_RE.search(text):
        return True
    return False


def _fallback_intent(text: str) -> IntentClassification:
    if _STOCKS_RE.search(text):
        return IntentClassification(
            intent=Intent.OUT_OF_SCOPE, tier="fallback", reason="fallback_out_of_scope"
        )
    if _GOAL_HINT_RE.search(text) or _matches(_ADVISORY_RES, text):
        return IntentClassification(
            intent=Intent.ADVISORY_OR_OPINION, tier="fallback", reason="fallback_advisory"
        )
    if _SCHEME_RE.search(text) or _FACT_ATTR_RE.search(text):
        return IntentClassification(
            intent=Intent.FACTUAL_SCHEME, tier="fallback", reason="fallback_factual"
        )
    return IntentClassification(
        intent=Intent.OUT_OF_SCOPE, tier="fallback", reason="fallback_out_of_scope"
    )


def parse_intent_label(raw: str) -> Optional[Intent]:
    """Parse a model payload into an Intent. Returns None if the label is unusable."""
    if not raw or not raw.strip():
        return None
    candidate = raw.strip()
    fence = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
    if fence:
        candidate = fence.group(0)
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        payload = None
    label = ""
    if isinstance(payload, dict):
        label = str(payload.get("intent", "")).strip()
    else:
        label = raw.strip().strip('"').strip()
    try:
        return Intent(label)
    except ValueError:
        return None


def _provider_has_key(settings: Settings) -> bool:
    if settings.llm_provider == "groq":
        return bool(settings.groq_api_key.strip())
    if settings.llm_provider == "openai":
        return bool(settings.openai_api_key.strip())
    return bool(settings.gemini_api_key.strip())


class LLMIntentClassifier:
    """Structured classifier. ``complete`` is injectable so tests never call a network."""

    def __init__(
        self,
        complete: Optional[CompleteFn] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self._complete = complete
        self._settings = settings

    def classify(self, query: str) -> Optional[Intent]:
        complete = self._complete or self._live_complete
        try:
            raw = complete(query, CLASSIFIER_TEMPERATURE)
        except Exception:
            return None
        return parse_intent_label(raw)

    def _live_complete(self, query: str, temperature: float) -> str:
        settings = self._settings or get_settings()
        if not _provider_has_key(settings):
            raise RuntimeError("llm_unavailable")
        if settings.llm_provider == "groq":
            return _complete_openai_compatible(
                api_key=settings.groq_api_key,
                base_url=settings.groq_base_url,
                model=settings.llm_model,
                query=query,
                temperature=temperature,
            )
        if settings.llm_provider == "openai":
            return _complete_openai_compatible(
                api_key=settings.openai_api_key,
                base_url=None,
                model=settings.llm_model,
                query=query,
                temperature=temperature,
            )
        return _complete_gemini(settings, query, temperature)


def _complete_openai_compatible(
    *,
    api_key: str,
    base_url: Optional[str],
    model: str,
    query: str,
    temperature: float,
) -> str:
    from openai import OpenAI

    client_kwargs = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=CLASSIFIER_MAX_TOKENS,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"Classify:\n{query}"},
        ],
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("empty_llm_response")
    return content


def _complete_gemini(settings: Settings, query: str, temperature: float) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.gemini_api_key)
    response = client.models.generate_content(
        model=settings.llm_model,
        contents=f"Classify:\n{query}",
        config=types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=CLASSIFIER_MAX_TOKENS,
            system_instruction=_SYSTEM_PROMPT,
            response_mime_type="application/json",
        ),
    )
    text = getattr(response, "text", None)
    if not text:
        raise RuntimeError("empty_llm_response")
    return text


def classify_intent(
    query: str,
    *,
    llm: Optional[IntentLLM] = None,
    allow_llm: bool = True,
) -> IntentClassification:
    """Classify a clean (post-PII) user query.

    Tier A rules win when they match, and the LLM is not called.
    When rules miss, Tier B uses ``llm`` if provided, otherwise the configured
    provider when an API key is present. Otherwise a conservative fallback runs.
    """
    text = (query or "").strip()
    if not text:
        return IntentClassification(
            intent=Intent.OUT_OF_SCOPE, tier="fallback", reason="empty_query"
        )

    ruled = _rule_intent(text)
    if ruled is not None:
        intent, reason = ruled
        return IntentClassification(intent=intent, tier="rules", reason=reason)

    if allow_llm:
        classifier = llm
        if classifier is None and _provider_has_key(get_settings()):
            classifier = LLMIntentClassifier().classify
        if classifier is not None:
            try:
                predicted = classifier(text)
            except Exception:
                predicted = None
            if predicted is not None:
                return IntentClassification(intent=predicted, tier="llm", reason="llm")

    return _fallback_intent(text)


def supported_intents() -> List[str]:
    """Stable label list used by the classifier prompt and tests."""
    return [item.value for item in Intent]
