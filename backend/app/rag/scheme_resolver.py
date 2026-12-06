"""Scheme entity extraction and per-thread co-reference resolution.

Maps user queries to canonical ``scheme_slug`` values via rapidfuzz + token
overlap against ``sources_manifest.json``, rewrites pronoun follow-ups using
``active_scheme_slug``, and returns a contract-compliant clarification when a
category mention is ambiguous across AMCs.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from backend.app.config import get_settings
from backend.app.manifest_schema import SchemeSource, SourcesManifest, load_sources_manifest
from backend.app.schemas import ValidatedResponse

ResolutionStatus = Literal["resolved", "coref", "ambiguous", "none"]

# Fuzzy floor for a named-scheme hit; gap below which near-ties are ambiguous.
_MIN_MATCH_SCORE: float = 72.0
_AMBIGUITY_SCORE_GAP: float = 8.0
_MIN_TOKEN_OVERLAP: float = 0.45

_PRONOUN_RE = re.compile(
    r"\b(?:its|it|this|that|the\s+(?:fund|scheme|same)|"
    r"said\s+(?:fund|scheme))\b",
    re.IGNORECASE,
)
_FOLLOWUP_PREFIX_RE = re.compile(
    r"^\s*(?:and|also|what\s+about|how\s+about)\b",
    re.IGNORECASE,
)
_STANDALONE_ATTR_RE = re.compile(
    r"^\s*(?:what\s+(?:is|are)\s+)?"
    r"(?:the\s+)?"
    r"(?:expense\s+ratio|total\s+expense\s+ratio|\bter\b|exit\s+load|"
    r"riskometer|benchmark(?:\s+index)?|lock[\s-]?in(?:\s+period)?|"
    r"min(?:imum)?\s+(?:sip|lumpsum)|investment\s+objective|"
    r"fund\s+manager|aum|stamp\s+duty)"
    r"(?:\s*\??)?\s*$",
    re.IGNORECASE,
)

_NOISE_TOKENS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "for",
        "to",
        "in",
        "on",
        "is",
        "are",
        "was",
        "were",
        "what",
        "whats",
        "which",
        "how",
        "do",
        "does",
        "can",
        "could",
        "please",
        "tell",
        "me",
        "about",
        "and",
        "or",
        "with",
        "from",
        "fund",
        "funds",
        "scheme",
        "schemes",
        "mutual",
        "direct",
        "growth",
        "plan",
        "its",
        "it",
        "this",
        "that",
        "same",
        "said",
    }
)

# Longer / more specific patterns first so "multi asset" wins over "multi cap".
_CATEGORY_PATTERNS: Sequence[Tuple[re.Pattern[str], str]] = (
    (re.compile(r"\bmulti[\s-]*asset(?:\s+allocation)?\b", re.IGNORECASE), "multi_asset"),
    (re.compile(r"\bsilver(?:\s+etf)?(?:\s+fof|\s+fund\s+of\s+fund)?\b", re.IGNORECASE), "silver"),
    (re.compile(r"\b(?:elss|tax[\s-]*saver|tax[\s-]*saving)\b", re.IGNORECASE), "elss"),
    (re.compile(r"\bethical\b", re.IGNORECASE), "ethical"),
    (re.compile(r"\bflexi[\s-]*cap\b", re.IGNORECASE), "flexi_cap"),
    (re.compile(r"\bmid[\s-]*cap\b", re.IGNORECASE), "mid_cap"),
    (re.compile(r"\bmulti[\s-]*cap\b", re.IGNORECASE), "multi_cap"),
    (re.compile(r"\bsmall[\s-]*cap\b", re.IGNORECASE), "small_cap"),
    (re.compile(r"\blarge[\s-]*cap\b", re.IGNORECASE), "large_cap"),
)

_SCHEME_CATEGORY_KEYS: dict[str, str] = {
    "hdfc-mid-cap-fund-direct-growth": "mid_cap",
    "hdfc-small-cap-fund-direct-growth": "small_cap",
    "hdfc-large-cap-fund-direct-growth": "large_cap",
    "hdfc-silver-etf-fof-direct-growth": "silver",
    "hdfc-multi-cap-fund-direct-growth": "multi_cap",
    "quantum-ethical-fund-direct-growth": "ethical",
    "quantum-small-cap-fund-direct-growth": "small_cap",
    "quantum-flexi-cap-fund-direct-growth": "flexi_cap",
    "quantum-elss-tax-saver-fund-direct-growth": "elss",
    "quantum-multi-asset-allocation-fund-direct-growth": "multi_asset",
}


class SchemeMatch(BaseModel):
    """Scored candidate from alias / name matching."""

    scheme_slug: str
    scheme_name: str
    amc: str
    score: float = Field(..., ge=0.0, le=100.0)
    matched_alias: str = ""


class SchemeResolution(BaseModel):
    """Outcome of entity + co-reference resolution for one user turn."""

    status: ResolutionStatus
    scheme_slug: Optional[str] = None
    scheme_name: Optional[str] = None
    amc: Optional[str] = None
    rewritten_query: str
    score: Optional[float] = None
    candidates: List[SchemeMatch] = Field(default_factory=list)
    clarification: Optional[ValidatedResponse] = None
    reason: str = Field(..., min_length=1)


@lru_cache(maxsize=1)
def _manifest() -> SourcesManifest:
    return load_sources_manifest(get_settings().sources_manifest_path)


def _education_citation() -> tuple[str, str]:
    for doc in _manifest().procedural_and_regulatory_sources:
        if doc.use_for_refusal_education and doc.authority == "AMFI":
            return str(doc.source_url), doc.title
    raise RuntimeError("missing_refusal_education_source")


def normalize_query(text: str) -> str:
    """Lowercase, strip punctuation noise, collapse hyphens/spaces."""
    cleaned = text.lower().replace("&", " and ")
    cleaned = cleaned.replace("-", " ")
    cleaned = re.sub(r"[^a-z0-9\s%]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _tokenize(text: str) -> List[str]:
    return [tok for tok in normalize_query(text).split() if tok and tok not in _NOISE_TOKENS]


def _detect_amc(query_norm: str) -> Optional[str]:
    has_hdfc = bool(re.search(r"\bhdfc\b", query_norm))
    has_quantum = bool(re.search(r"\bquantum\b", query_norm))
    if has_hdfc and not has_quantum:
        return "HDFC Mutual Fund"
    if has_quantum and not has_hdfc:
        return "Quantum Mutual Fund"
    return None


def _detect_categories(query_norm: str) -> List[str]:
    hits: List[str] = []
    for pattern, key in _CATEGORY_PATTERNS:
        if pattern.search(query_norm) and key not in hits:
            hits.append(key)
    return hits


def _scheme_by_slug(slug: str) -> Optional[SchemeSource]:
    for scheme in _manifest().schemes:
        if scheme.scheme_slug == slug:
            return scheme
    return None


def _alias_phrases(scheme: SchemeSource) -> List[str]:
    phrases = [scheme.scheme_name, *scheme.aliases]
    # Compact variants without "fund" / "direct growth" help short queries.
    extras: List[str] = []
    for phrase in phrases:
        norm = normalize_query(phrase)
        extras.append(norm)
        extras.append(re.sub(r"\bfund\b", " ", norm))
        extras.append(re.sub(r"\bdirect(?:\s+growth)?\b", " ", norm))
    deduped: List[str] = []
    seen: set[str] = set()
    for item in extras:
        compact = re.sub(r"\s+", " ", item).strip()
        if compact and compact not in seen:
            seen.add(compact)
            deduped.append(compact)
    return deduped


def _token_overlap(query_tokens: Sequence[str], alias_tokens: Sequence[str]) -> float:
    if not query_tokens or not alias_tokens:
        return 0.0
    q_set = set(query_tokens)
    a_set = set(alias_tokens)
    return len(q_set & a_set) / len(a_set)


def _score_scheme(query_norm: str, query_tokens: Sequence[str], scheme: SchemeSource) -> SchemeMatch:
    best_score = 0.0
    best_alias = ""
    for alias in _alias_phrases(scheme):
        alias_tokens = _tokenize(alias)
        fuzzy = float(
            max(
                fuzz.token_set_ratio(query_norm, alias),
                fuzz.partial_ratio(query_norm, alias),
                fuzz.token_sort_ratio(query_norm, alias),
            )
        )
        overlap = _token_overlap(query_tokens, alias_tokens)
        # Blend fuzzy score with token coverage so "mid" never ties "multi".
        blended = (0.7 * fuzzy) + (30.0 * overlap)
        if overlap < _MIN_TOKEN_OVERLAP and fuzzy < 90.0:
            blended *= 0.85
        if blended > best_score:
            best_score = blended
            best_alias = alias

    amc_hint = _detect_amc(query_norm)
    categories = _detect_categories(query_norm)
    scheme_cat = _SCHEME_CATEGORY_KEYS.get(scheme.scheme_slug)

    if amc_hint and scheme.amc == amc_hint:
        best_score += 8.0
    elif amc_hint and scheme.amc != amc_hint:
        best_score -= 25.0

    if categories:
        if scheme_cat in categories:
            best_score += 12.0
        else:
            best_score -= 20.0

    return SchemeMatch(
        scheme_slug=scheme.scheme_slug,
        scheme_name=scheme.scheme_name,
        amc=scheme.amc,
        score=round(max(0.0, min(best_score, 100.0)), 2),
        matched_alias=best_alias,
    )


def find_scheme_matches(query: str, *, limit: int = 5) -> List[SchemeMatch]:
    """Rank all schemes for ``query``; highest score first."""
    query_norm = normalize_query(query)
    if not query_norm:
        return []
    query_tokens = _tokenize(query_norm)
    amc_hint = _detect_amc(query_norm)
    categories = _detect_categories(query_norm)

    scored: List[SchemeMatch] = []
    for scheme in _manifest().schemes:
        if amc_hint and scheme.amc != amc_hint:
            # Still score for diagnostics, but heavily penalized inside _score_scheme.
            pass
        if categories:
            scheme_cat = _SCHEME_CATEGORY_KEYS.get(scheme.scheme_slug)
            if scheme_cat and scheme_cat not in categories and amc_hint is None:
                # Keep scoring; category mismatch penalty applies in _score_scheme.
                pass
        scored.append(_score_scheme(query_norm, query_tokens, scheme))

    scored.sort(key=lambda m: m.score, reverse=True)
    return scored[: max(1, limit)]


def looks_like_coreference(query: str) -> bool:
    """True when the query likely refers to a previously named scheme."""
    text = query.strip()
    if not text:
        return False
    if _PRONOUN_RE.search(text):
        return True
    if _FOLLOWUP_PREFIX_RE.search(text) and not _detect_amc(normalize_query(text)):
        return True
    if _STANDALONE_ATTR_RE.match(text) and not _detect_amc(normalize_query(text)):
        # Bare attribute follow-ups like "exit load?" or "And benchmark?"
        categories = _detect_categories(normalize_query(text))
        if not categories:
            return True
    return False


def rewrite_query_with_scheme(query: str, scheme: SchemeSource) -> str:
    """Produce a standalone retrieval query naming ``scheme`` explicitly."""
    text = query.strip()
    name = scheme.scheme_name

    if _PRONOUN_RE.search(text):
        rewritten = _PRONOUN_RE.sub(f"the {name}", text, count=1)
        # "the the Name" if pattern already had "the fund"
        rewritten = re.sub(r"\bthe\s+the\b", "the", rewritten, flags=re.IGNORECASE)
        if name.lower() in normalize_query(rewritten):
            return re.sub(r"\s+", " ", rewritten).strip()

    # Strip leading discourse markers then append the scheme phrase.
    stripped = _FOLLOWUP_PREFIX_RE.sub("", text).strip(" ?")
    stripped = re.sub(r"^\s*what\s+(?:is|are)\s+", "", stripped, flags=re.IGNORECASE)
    stripped = stripped.strip(" ?") or text.strip(" ?")

    if name.lower() in normalize_query(stripped):
        return stripped if stripped.endswith("?") else f"{stripped}?"

    attr = stripped.rstrip("?").strip()
    if not attr:
        return f"Facts about {name}"
    # Prefer "What is the <attr> of <scheme>?"
    if re.match(
        r"^(?:expense\s+ratio|total\s+expense\s+ratio|ter|exit\s+load|riskometer|"
        r"benchmark(?:\s+index)?|lock[\s-]?in(?:\s+period)?|"
        r"min(?:imum)?\s+(?:sip|lumpsum)|investment\s+objective)$",
        attr,
        flags=re.IGNORECASE,
    ):
        return f"What is the {attr} of {name}?"
    return f"{attr} of {name}?"


def build_clarification(
    candidates: Sequence[SchemeMatch],
    *,
    last_updated: Optional[str] = None,
) -> ValidatedResponse:
    """Contract-compliant clarification when AMC/scheme is ambiguous."""
    unique: List[SchemeMatch] = []
    seen: set[str] = set()
    for match in candidates:
        if match.scheme_slug in seen:
            continue
        seen.add(match.scheme_slug)
        unique.append(match)

    if len(unique) >= 2:
        examples = f"{unique[0].scheme_name} or {unique[1].scheme_name}"
    elif unique:
        examples = unique[0].scheme_name
    else:
        examples = (
            "HDFC Small Cap Fund Direct Growth or Quantum Small Cap Fund Direct Growth"
        )

    body = (
        "That description matches more than one supported Direct Growth scheme. "
        f"Please specify the AMC, for example {examples}."
    )
    citation_url, citation_label = _education_citation()
    snapshot = last_updated or _manifest().last_reviewed
    return ValidatedResponse(
        body=body,
        citation_url=citation_url,
        citation_label=citation_label,
        last_updated=snapshot,
        response_type="clarification",
    )


def _top_cluster(matches: Sequence[SchemeMatch]) -> List[SchemeMatch]:
    if not matches:
        return []
    top = matches[0]
    if top.score < _MIN_MATCH_SCORE:
        return []
    cluster = [top]
    for match in matches[1:]:
        if top.score - match.score <= _AMBIGUITY_SCORE_GAP and match.score >= _MIN_MATCH_SCORE:
            cluster.append(match)
        else:
            break
    return cluster


def resolve_scheme(
    query: str,
    *,
    active_scheme_slug: Optional[str] = None,
    last_updated: Optional[str] = None,
) -> SchemeResolution:
    """Resolve a scheme entity or rewrite a co-referential follow-up.

    Returns ``ambiguous`` with a clarification response when a category is
    named without an AMC and no usable ``active_scheme_slug`` exists.
    """
    text = (query or "").strip()
    if not text:
        return SchemeResolution(
            status="none",
            rewritten_query="",
            reason="empty_query",
        )

    matches = find_scheme_matches(text)
    cluster = _top_cluster(matches)
    query_norm = normalize_query(text)
    amc_hint = _detect_amc(query_norm)
    categories = _detect_categories(query_norm)
    active = _scheme_by_slug(active_scheme_slug) if active_scheme_slug else None

    # Explicit unique hit.
    if len(cluster) == 1:
        winner = cluster[0]
        scheme = _scheme_by_slug(winner.scheme_slug)
        assert scheme is not None
        name_already_present = normalize_query(scheme.scheme_name) in query_norm or any(
            normalize_query(alias) in query_norm for alias in scheme.aliases
        )
        return SchemeResolution(
            status="resolved",
            scheme_slug=scheme.scheme_slug,
            scheme_name=scheme.scheme_name,
            amc=scheme.amc,
            rewritten_query=text
            if name_already_present
            else rewrite_query_with_scheme(text, scheme),
            score=winner.score,
            candidates=list(matches[:3]),
            reason="unique_alias_match",
        )

    # Near-tie cluster: prefer active scheme when it is one of the candidates.
    if len(cluster) > 1:
        if active and any(m.scheme_slug == active.scheme_slug for m in cluster):
            return SchemeResolution(
                status="coref",
                scheme_slug=active.scheme_slug,
                scheme_name=active.scheme_name,
                amc=active.amc,
                rewritten_query=rewrite_query_with_scheme(text, active),
                score=next(m.score for m in cluster if m.scheme_slug == active.scheme_slug),
                candidates=list(cluster),
                reason="ambiguous_resolved_via_active_scheme",
            )
        # Distinct AMCs for the same category without an AMC cue → clarify.
        amcs = {m.amc for m in cluster}
        if len(amcs) > 1 and amc_hint is None:
            clarification = build_clarification(cluster, last_updated=last_updated)
            return SchemeResolution(
                status="ambiguous",
                rewritten_query=text,
                candidates=list(cluster),
                clarification=clarification,
                reason="ambiguous_category_without_amc",
            )
        # Same AMC near-tie (e.g. mid vs multi without a clear category): clarify.
        if categories and len({_SCHEME_CATEGORY_KEYS.get(m.scheme_slug) for m in cluster}) > 1:
            clarification = build_clarification(cluster, last_updated=last_updated)
            return SchemeResolution(
                status="ambiguous",
                rewritten_query=text,
                candidates=list(cluster),
                clarification=clarification,
                reason="ambiguous_intra_amc_category",
            )
        # Fall through to best match when AMC was specified and one scheme leads.
        winner = cluster[0]
        scheme = _scheme_by_slug(winner.scheme_slug)
        assert scheme is not None
        return SchemeResolution(
            status="resolved",
            scheme_slug=scheme.scheme_slug,
            scheme_name=scheme.scheme_name,
            amc=scheme.amc,
            rewritten_query=text,
            score=winner.score,
            candidates=list(cluster),
            reason="best_of_near_tie_with_amc",
        )

    # No strong named match: try co-reference against thread state.
    if active and looks_like_coreference(text):
        return SchemeResolution(
            status="coref",
            scheme_slug=active.scheme_slug,
            scheme_name=active.scheme_name,
            amc=active.amc,
            rewritten_query=rewrite_query_with_scheme(text, active),
            candidates=list(matches[:3]),
            reason="pronoun_or_followup_coref",
        )

    # Ambiguous category-only mention with no active scheme.
    if categories and amc_hint is None and active is None:
        category_matches = [
            m
            for m in matches
            if _SCHEME_CATEGORY_KEYS.get(m.scheme_slug) in categories
            and m.score >= (_MIN_MATCH_SCORE - 15.0)
        ]
        amcs = {m.amc for m in category_matches}
        if len(amcs) > 1:
            clarification = build_clarification(category_matches, last_updated=last_updated)
            return SchemeResolution(
                status="ambiguous",
                rewritten_query=text,
                candidates=list(category_matches),
                clarification=clarification,
                reason="category_only_ambiguous",
            )

    return SchemeResolution(
        status="none",
        rewritten_query=text,
        candidates=list(matches[:3]),
        reason="no_scheme_entity",
    )


def get_scheme_resolver_manifest() -> SourcesManifest:
    """Expose the cached manifest (useful for tests)."""
    return _manifest()
