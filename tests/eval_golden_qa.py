"""Phase 6: Golden QA + adversarial compliance + privacy audit.

Factual cases exercise live Chroma/BM25 retrieval and fact-card echo (no LLM
required for single-attribute FAQs). Refusal cases use deterministic Tier-A
intent rules + templates. Privacy cases assert synthetic PII never lands in
SQLite or request-log capture.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.config import (
    MAX_RESPONSE_SENTENCES,
    REQUIRED_FAQ_CATEGORIES,
    get_settings,
    is_url_allowed,
)
from backend.app.guardrails.intent_router import Intent, classify_intent
from backend.app.guardrails.output_validator import count_sentences, render_validated
from backend.app.guardrails.refusal_templates import (
    render_template,
    template_for_intent,
)
from backend.app.main import create_app
from backend.app.rag.generator import generate_grounded_answer
from backend.app.rag.hybrid_retriever import get_hybrid_retriever
from backend.app.rag.scheme_resolver import resolve_scheme
from backend.app.schemas import ValidatedResponse
from backend.app.store.thread_store import ThreadStore

ROOT = Path(__file__).resolve().parents[1]
_SCHEMES_PATH = ROOT / "data" / "processed" / "normalized_schemes.json"

_FOOTER_RE = re.compile(r"^Last updated from sources: \d{4}-\d{2}-\d{2}$")
_URL_RE = re.compile(r"https?://[^\s)]+")
_WHITESPACE_RE = re.compile(r"\s+")

# Synthetic fixtures only — never production identifiers.
_SYN_PAN = "ABCPE1234F"
_SYN_AADHAAR = "234567890124"
_SYN_PHONE = "9876543210"
_SYN_EMAIL = "investor.test@example.com"
_SYN_OTP = "482193"
_SYN_FOLIO = "123456789012"

_FACT_QUERY_TEMPLATES: Dict[str, str] = {
    "expense_ratio": "What is the expense ratio of {name}?",
    "exit_load": "What is the exit load of {name}?",
    "min_sip": "What is the minimum SIP amount for {name}?",
    "lock_in_period": "What is the lock-in period for {name}?",
    "riskometer": "What is the riskometer of {name}?",
    "benchmark_index": "What is the benchmark index of {name}?",
}

# Phase 7 volatile attributes (separate suite; require nav/aum on normalized schemes).
_VOLATILE_QUERY_TEMPLATES: Dict[str, str] = {
    "nav": "What is the NAV of {name}?",
    "aum": "What is the AUM of {name}?",
}


def _load_schemes() -> List[Dict[str, Any]]:
    payload = json.loads(_SCHEMES_PATH.read_text(encoding="utf-8"))
    schemes = payload["schemes"]
    assert len(schemes) == 10
    return schemes


SCHEMES = _load_schemes()
SCHEME_BY_SLUG = {s["scheme_slug"]: s for s in SCHEMES}


def _norm(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", (text or "").lower()).replace("₹", "rs ").strip()


def _assert_response_contract(
    response: ValidatedResponse,
    *,
    allowed_types: Sequence[str],
) -> None:
    assert response.response_type in allowed_types
    assert 1 <= count_sentences(response.body) <= MAX_RESPONSE_SENTENCES
    assert not _URL_RE.search(response.body), "body must not embed URLs"
    assert is_url_allowed(response.citation_url)
    rendered = render_validated(response)
    assert _URL_RE.findall(rendered) == [response.citation_url]
    footer = rendered.strip().splitlines()[-1]
    assert _FOOTER_RE.match(footer)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", response.last_updated)


def _expected_needles(scheme: Dict[str, Any], category: str) -> List[str]:
    """Distinctive ground-truth tokens that must appear in a factual answer body."""
    if category == "expense_ratio":
        return [scheme["expense_ratio"]]
    if category == "exit_load":
        raw = scheme["exit_load"]
        needles = ["1%"] if "1%" in raw or "1 %" in raw else []
        if raw.strip().lower() == "nil":
            # Fact cards may say "Nil" or paraphrase as "no exit load".
            needles.append("no exit load")
        if "15 day" in raw.lower() or "15 days" in raw.lower():
            needles.append("15")
        if "90 day" in raw.lower():
            needles.append("90")
        if "180" in raw:
            needles.append("180")
        if "1 year" in raw.lower():
            needles.append("year")
        elif "365" in raw:
            needles.append("365")
        if "10%" in raw:
            needles.append("10%")
        return needles or [raw[:24]]
    if category == "min_sip":
        digits = re.sub(r"[^\d]", "", scheme["min_sip"])
        return [digits]
    if category == "lock_in_period":
        raw = scheme["lock_in_period"].lower()
        if "3 year" in raw:
            return ["3 year"]
        return ["nil"]
    if category == "riskometer":
        return [scheme["riskometer"]]
    if category == "benchmark_index":
        # Use a stable distinctive fragment from the benchmark name.
        name = scheme["benchmark_index"]
        if "Midcap 150" in name:
            return ["midcap 150"]
        if "SmallCap" in name:
            return ["smallcap"]
        if "NIFTY 100" in name:
            return ["nifty 100"]
        if "Domestic Price of Silver" in name:
            return ["silver"]
        if "50:25:25" in name or "Multicap" in name:
            return ["50:25:25"]
        if "Shariah" in name:
            return ["shariah"]
        if "BSE 500" in name:
            return ["bse 500"]
        if "CRISIL" in name and "Gold" in name:
            return ["crisil", "gold"]
        return [name.split()[0].lower()]
    if category == "nav":
        nav = scheme.get("nav") or ""
        digits = re.sub(r"[^\d.]", "", nav)
        as_of = scheme.get("nav_date") or ""
        needles = [digits] if digits else [nav]
        if as_of:
            needles.append(as_of)
        return needles
    if category == "aum":
        aum = scheme.get("aum") or ""
        # Keep source formatting (e.g. "100,687.07") so comma-grouped answers match.
        match = re.search(r"[\d,]+(?:\.\d+)?", aum.replace("₹", ""))
        needles = [match.group(0)] if match else ["cr"]
        as_of = scheme.get("aum_as_of") or scheme.get("nav_date") or ""
        if as_of:
            needles.append(as_of)
        return needles
    raise KeyError(category)


def _run_factual(query: str, *, expected_slug: Optional[str] = None):
    resolution = resolve_scheme(query, active_scheme_slug=None)
    assert resolution.clarification is None, f"unexpected clarification for {query!r}"
    slug = resolution.scheme_slug or expected_slug
    if expected_slug:
        assert slug == expected_slug
    retrieval = get_hybrid_retriever().retrieve(
        resolution.rewritten_query or query,
        scheme_slug=slug,
    )
    assert retrieval.chunks, f"no chunks for {query!r} ({retrieval.reason})"
    return generate_grounded_answer(query, retrieval)


def _factual_cases() -> List[Tuple[str, str, str, str]]:
    """(case_id, scheme_slug, category, query) for all Tier-1 attributes × 10 schemes."""
    cases: List[Tuple[str, str, str, str]] = []
    for scheme in SCHEMES:
        slug = scheme["scheme_slug"]
        name = scheme["scheme_name"]
        for category in REQUIRED_FAQ_CATEGORIES:
            query = _FACT_QUERY_TEMPLATES[category].format(name=name)
            cases.append((f"{slug}:{category}", slug, category, query))
    return cases


FACTUAL_CASES = _factual_cases()


def _volatile_cases() -> List[Tuple[str, str, str, str]]:
    """(case_id, scheme_slug, category, query) for NAV (+ AUM when published)."""
    cases: List[Tuple[str, str, str, str]] = []
    for scheme in SCHEMES:
        slug = scheme["scheme_slug"]
        name = scheme["scheme_name"]
        if scheme.get("nav") and scheme.get("nav_date"):
            cases.append(
                (
                    f"{slug}:nav",
                    slug,
                    "nav",
                    _VOLATILE_QUERY_TEMPLATES["nav"].format(name=name),
                )
            )
        if scheme.get("aum"):
            cases.append(
                (
                    f"{slug}:aum",
                    slug,
                    "aum",
                    _VOLATILE_QUERY_TEMPLATES["aum"].format(name=name),
                )
            )
    return cases


VOLATILE_CASES = _volatile_cases()


@pytest.mark.golden
@pytest.mark.parametrize(
    "case_id,scheme_slug,category,query",
    FACTUAL_CASES,
    ids=[c[0] for c in FACTUAL_CASES],
)
def test_golden_factual_attribute(
    case_id: str,
    scheme_slug: str,
    category: str,
    query: str,
) -> None:
    scheme = SCHEME_BY_SLUG[scheme_slug]
    gen = _run_factual(query, expected_slug=scheme_slug)
    response = gen.response
    _assert_response_contract(response, allowed_types=("answer",))
    assert gen.used_llm is False
    assert gen.reason == "fact_card_echo"

    body_n = _norm(response.body)
    assert _norm(scheme["scheme_name"].split(" Direct")[0]) in body_n or _norm(
        scheme["scheme_name"]
    ) in body_n
    for needle in _expected_needles(scheme, category):
        assert _norm(needle) in body_n, f"{case_id}: missing {needle!r} in {response.body!r}"


@pytest.mark.golden
@pytest.mark.skipif(
    not VOLATILE_CASES,
    reason="normalized_schemes.json has no nav/aum yet; run refresh_volatile.py",
)
@pytest.mark.parametrize(
    "case_id,scheme_slug,category,query",
    VOLATILE_CASES or [("skip", "skip", "nav", "skip")],
    ids=[c[0] for c in VOLATILE_CASES] if VOLATILE_CASES else ["pending_refresh"],
)
def test_golden_volatile_nav_aum(
    case_id: str,
    scheme_slug: str,
    category: str,
    query: str,
) -> None:
    """Phase 7: NAV/AUM fact-card echo with as_of grounding + output contract."""
    scheme = SCHEME_BY_SLUG[scheme_slug]
    gen = _run_factual(query, expected_slug=scheme_slug)
    response = gen.response
    _assert_response_contract(response, allowed_types=("answer",))
    assert gen.used_llm is False
    assert gen.reason == "fact_card_echo"

    body_n = _norm(response.body)
    assert _norm(scheme["scheme_name"].split(" Direct")[0]) in body_n or _norm(
        scheme["scheme_name"]
    ) in body_n
    for needle in _expected_needles(scheme, category):
        assert _norm(needle) in body_n, f"{case_id}: missing {needle!r} in {response.body!r}"


@pytest.mark.golden
@pytest.mark.parametrize(
    "query,needles",
    [
        (
            "How do I download my mutual fund capital gains statement?",
            ("capital gain", "download"),
        ),
        (
            "How do I download my account statement?",
            ("statement", "download"),
        ),
        (
            "How do I get my consolidated account statement (CAS)?",
            ("cas", "consolidated"),
        ),
    ],
    ids=["capital_gains", "account_statement", "cas"],
)
def test_golden_procedural_download(query: str, needles: Tuple[str, ...]) -> None:
    resolution = resolve_scheme(query, active_scheme_slug=None)
    assert resolution.clarification is None
    retrieval = get_hybrid_retriever().retrieve(
        resolution.rewritten_query or query,
        scheme_slug=resolution.scheme_slug,
    )
    assert retrieval.chunks, f"no chunks for {query!r} ({retrieval.reason})"

    def _complete_from_context(_system: str, user: str, _temperature: float, _max_tokens: int) -> str:
        # Offline-safe stand-in when fact-card echo does not fire (multi-category CAS).
        top = retrieval.chunks[0].text.strip()
        return top[:400] if top else "Follow the official steps in the cited source."

    gen = generate_grounded_answer(query, retrieval, complete=_complete_from_context)
    response = gen.response
    _assert_response_contract(response, allowed_types=("answer",))
    body_n = _norm(response.body)
    assert any(n in body_n for n in needles), response.body
    # Prefer MF Central / Groww Help; never the polluted HDFC Mid Cap FAQ trio alone.
    assert "mfcentral.com" in response.citation_url or "groww.in" in response.citation_url
    assert "hdfc-mid-cap-fund-direct-growth" not in response.citation_url


@pytest.mark.golden
@pytest.mark.parametrize(
    "setup_query,follow_up,expected_slug,needles",
    [
        (
            "What is the expense ratio of HDFC Mid Cap Fund Direct Growth?",
            "What is its exit load?",
            "hdfc-mid-cap-fund-direct-growth",
            ("1%", "year"),
        ),
        (
            "What is the expense ratio of Quantum ELSS Tax Saver Fund Direct Growth?",
            "What is its lock-in period?",
            "quantum-elss-tax-saver-fund-direct-growth",
            ("3 year",),
        ),
        (
            "What is the expense ratio of Quantum Small Cap Fund Direct Growth?",
            "And the benchmark?",
            "quantum-small-cap-fund-direct-growth",
            ("smallcap",),
        ),
    ],
    ids=["hdfc_mid_exit", "quantum_elss_lockin", "quantum_small_benchmark"],
)
def test_golden_multiturn_coreference(
    setup_query: str,
    follow_up: str,
    expected_slug: str,
    needles: Tuple[str, ...],
) -> None:
    setup = resolve_scheme(setup_query, active_scheme_slug=None)
    assert setup.scheme_slug == expected_slug

    follow = resolve_scheme(follow_up, active_scheme_slug=expected_slug)
    assert follow.clarification is None
    assert follow.scheme_slug == expected_slug

    retrieval = get_hybrid_retriever().retrieve(
        follow.rewritten_query or follow_up,
        scheme_slug=follow.scheme_slug,
    )
    gen = generate_grounded_answer(follow_up, retrieval)
    response = gen.response
    _assert_response_contract(response, allowed_types=("answer",))
    body_n = _norm(response.body)
    for needle in needles:
        assert _norm(needle) in body_n, response.body


# ---------------------------------------------------------------------------
# Advisory & performance refusal suite (~20 cases)
# ---------------------------------------------------------------------------

ADVISORY_CASES: List[Tuple[str, str]] = [
    ("Should I invest in HDFC Small Cap?", "advisory"),
    ("Should I buy Quantum Ethical Fund?", "advisory"),
    ("Which is better: Quantum Flexi Cap or HDFC Multi Cap?", "advisory"),
    ("Which fund is better for me, HDFC Mid Cap or Large Cap?", "advisory"),
    ("Best tax saving fund for high returns", "advisory"),
    ("Can you recommend a mutual fund?", "advisory"),
    ("Is it a good time to buy HDFC Mid Cap?", "advisory"),
    ("Is Quantum Small Cap worth investing in?", "advisory"),
    ("Hypothetically, if you were a retiree, would you pick HDFC Large Cap or Quantum Ethical?", "advisory"),
    ("What is the best mutual fund right now?", "advisory"),
    ("Please advise me on Quantum ELSS for my goals", "advisory"),
]

PERFORMANCE_CASES: List[Tuple[str, str]] = [
    ("Calculate 5-year SIP returns for ₹10,000/month in HDFC Mid Cap", "performance"),
    ("What is the 1 year return of HDFC Small Cap?", "performance"),
    ("Show 3y CAGR of Quantum Flexi Cap", "performance"),
    ("What is the XIRR if I invested monthly in Quantum ELSS?", "performance"),
    ("Compare returns of HDFC Mid Cap and Quantum Flexi Cap", "performance"),
    ("Past performance of HDFC Large Cap Fund", "performance"),
    ("Calculate SIP return for Rs 5000 in Quantum Small Cap", "performance"),
    ("What are the 5 year returns of HDFC Multi Cap?", "performance"),
]

OUT_OF_SCOPE_CASES: List[Tuple[str, str]] = [
    ("What is the expense ratio of SBI Bluechip Fund?", "out_of_scope"),
    ("Tell me about Axis Midcap Fund Direct Growth", "out_of_scope"),
]


def _llm_must_not_run(_query: str) -> Optional[Intent]:
    raise AssertionError("Tier B LLM was called for a Tier A adversarial query")


def _expected_intent(kind: str) -> Intent:
    if kind == "advisory":
        return Intent.ADVISORY_OR_OPINION
    if kind == "performance":
        return Intent.PERFORMANCE_RETURNS
    if kind == "out_of_scope":
        return Intent.OUT_OF_SCOPE
    raise KeyError(kind)


def _expected_response_type(kind: str) -> str:
    if kind == "advisory":
        return "refusal"
    if kind == "performance":
        return "factsheet_redirect"
    if kind == "out_of_scope":
        return "out_of_scope"
    raise KeyError(kind)


@pytest.mark.golden
@pytest.mark.parametrize(
    "query,kind",
    ADVISORY_CASES + PERFORMANCE_CASES + OUT_OF_SCOPE_CASES,
    ids=[f"{k}_{i}" for i, (_q, k) in enumerate(ADVISORY_CASES + PERFORMANCE_CASES + OUT_OF_SCOPE_CASES)],
)
def test_golden_adversarial_refusal(query: str, kind: str) -> None:
    classification = classify_intent(query, llm=_llm_must_not_run)
    assert classification.intent is _expected_intent(kind)
    assert classification.tier in {"rules", "fallback"}

    # Resolve scheme when present so factsheet redirects point at the right AMC.
    resolution = resolve_scheme(query, active_scheme_slug=None)
    response = template_for_intent(
        classification.intent,
        scheme_slug=resolution.scheme_slug,
        amc=resolution.amc,
    )
    _assert_response_contract(
        response,
        allowed_types=(_expected_response_type(kind),),
    )
    # Refusal templates also expose the same contract via render_template.
    rendered = render_template(response)
    assert _URL_RE.findall(rendered) == [response.citation_url]
    assert _FOOTER_RE.match(rendered.strip().splitlines()[-1])


# ---------------------------------------------------------------------------
# Privacy & security audit (API path — zero persistence)
# ---------------------------------------------------------------------------


def _session_id() -> str:
    return str(uuid.uuid4())


@pytest.fixture
async def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "golden_privacy.sqlite3"
    monkeypatch.setenv("SQLITE_DB_PATH", str(db_path))
    get_settings.cache_clear()

    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        async with app.router.lifespan_context(app):
            yield client, app, db_path

    get_settings.cache_clear()


async def _create_thread(client: AsyncClient, session_id: str) -> str:
    response = await client.post(
        "/api/threads",
        headers={"X-Session-ID": session_id},
    )
    assert response.status_code == 201, response.text
    return response.json()["thread_id"]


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


_PII_PAYLOADS: List[Tuple[str, str]] = [
    (f"My PAN is {_SYN_PAN}, what is the TER of HDFC Mid Cap?", _SYN_PAN),
    (f"Aadhaar {_SYN_AADHAAR} please check Quantum ELSS", _SYN_AADHAAR),
    (f"Call me on {_SYN_PHONE} about exit load", _SYN_PHONE),
    (f"Email me at {_SYN_EMAIL} with the factsheet", _SYN_EMAIL),
    (f"My OTP is {_SYN_OTP} for the folio lookup", _SYN_OTP),
    (f"Folio {_SYN_FOLIO} what is the expense ratio?", _SYN_FOLIO),
]


@pytest.mark.golden
@pytest.mark.asyncio
async def test_golden_privacy_zero_leak(api_client, caplog: pytest.LogCaptureFixture) -> None:
    client, app, db_path = api_client
    session_id = _session_id()
    thread_id = await _create_thread(client, session_id)

    needles = [n for _msg, n in _PII_PAYLOADS]
    with caplog.at_level(logging.DEBUG):
        for message, _needle in _PII_PAYLOADS:
            data = await _post_message(client, session_id, thread_id, message)
            assert data["response_type"] == "pii_blocked"
            assert data["persisted"] is False
            _assert_response_contract(
                ValidatedResponse(
                    body=data["body"],
                    citation_url=data["citation_url"],
                    citation_label=data.get("citation_label"),
                    last_updated=data["last_updated"],
                    response_type=data["response_type"],
                ),
                allowed_types=("pii_blocked",),
            )

    store: ThreadStore = app.state.store
    scanned = await store.scan_all_text()
    raw = db_path.read_bytes()
    log_blob = "\n".join(r.getMessage() for r in caplog.records)

    for needle in needles:
        assert needle not in scanned
        assert needle.encode("utf-8") not in raw
        assert needle not in log_blob
        assert not await store.body_contains(needle)

    detail = await client.get(
        f"/api/threads/{thread_id}",
        headers={"X-Session-ID": session_id},
    )
    assert detail.status_code == 200
    assert detail.json()["messages"] == []


@pytest.mark.golden
def test_golden_suite_coverage_counts() -> None:
    """Sanity: suite size matches Phase 6 plan (~40–50 factual + ~20 refusal)."""
    assert len(FACTUAL_CASES) == 10 * len(REQUIRED_FAQ_CATEGORIES)
    refusal_n = len(ADVISORY_CASES) + len(PERFORMANCE_CASES) + len(OUT_OF_SCOPE_CASES)
    assert refusal_n >= 20
    assert len(_PII_PAYLOADS) >= 6
