"""Build ``data/processed/chunks.jsonl`` from normalized schemes + usable snapshots.

Schema-driven hybrid chunker (Phase 1 Task 3):
  - Tier-1 Atomic Fact Cards (8 x 10 = 80)
  - Tier-2 enrichment cards from Groww ``mfServerSideData`` (optional)
  - scheme_profile parent chunks (10)
  - Heading/Q&A-aware procedural & regulatory chunks (scheme_slug=\"*\")
  - Deduped generic Groww FAQs; hard-exclude performance/advisory content
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings, is_url_allowed  # noqa: E402
from backend.app.manifest_schema import SourcesManifest, load_sources_manifest  # noqa: E402
from backend.app.rag.chunk_models import (  # noqa: E402
    TIER1_FACT_CATEGORIES,
    VOLATILE_FACT_CATEGORIES,
    CorpusChunk,
    authority_for_url,
    build_embed_text,
    content_sha256,
    make_chunk_id,
    make_volatile_chunk_id,
)
from scripts.build_index import (  # noqa: E402
    normalize_as_of_date,
    normalize_aum_display,
    normalize_nav,
)

logger = logging.getLogger("build_chunks")

FLEXI_CAP_SLUG = "quantum-flexi-cap-fund-direct-growth"
ELSS_SLUG = "quantum-elss-tax-saver-fund-direct-growth"
FLEXI_CAP_TER_NOTE = (
    "Direct TER 1.76% vs base expense ratio ~0.47% (delta ~1.29 pp) exceeds the "
    "0.50 pp sanity band used for other Direct plans; verify against Quantum AMC TER disclosure."
)

# Approximate token budgets for procedural/regulatory sections.
MIN_SECTION_TOKENS = 40
MAX_SECTION_TOKENS = 350
CHARS_PER_TOKEN = 4

FACT_TEMPLATES = {
    "expense_ratio": (
        "The expense ratio (Direct Plan TER) of {scheme_name} ({plan_type} plan) is {value}."
    ),
    "exit_load": "The exit load for {scheme_name} ({plan_type} plan) is: {value}",
    "min_sip": "The minimum SIP amount for {scheme_name} ({plan_type} plan) is {value}.",
    "min_lumpsum": (
        "The minimum lumpsum investment amount for {scheme_name} ({plan_type} plan) is {value}."
    ),
    "lock_in_period": "The lock-in period for {scheme_name} ({plan_type} plan) is {value}.",
    "riskometer": (
        "The SEBI Riskometer classification for {scheme_name} ({plan_type} plan) is {value}."
    ),
    "benchmark_index": "The benchmark index for {scheme_name} ({plan_type} plan) is {value}.",
    "investment_objective": (
        "The investment objective of {scheme_name} ({plan_type} plan) is: {value}"
    ),
}

PROFILE_FIELD_LABELS = {
    "expense_ratio": "Expense ratio",
    "exit_load": "Exit load",
    "min_sip": "Minimum SIP",
    "min_lumpsum": "Minimum lumpsum",
    "lock_in_period": "Lock-in period",
    "riskometer": "Riskometer",
    "benchmark_index": "Benchmark",
    "investment_objective": "Investment objective",
}

# Groww FAQ templates to keep once (scheme-agnostic). Others are dropped.
KEEP_FAQ_PATTERNS = (
    re.compile(r"^how to invest\b", re.I),
    re.compile(r"^how to redeem\b", re.I),
    re.compile(r"^can i invest in sip and lump", re.I),
)

# Hard exclusions / redundant FAQ topics (never indexed).
DROP_FAQ_PATTERNS = (
    re.compile(r"what kind of returns", re.I),
    re.compile(r"expense ratio", re.I),
    re.compile(r"\baum\b", re.I),
    re.compile(r"\bnav\b", re.I),
    re.compile(r"\bpe and pb\b", re.I),
    re.compile(r"\breturns?\b", re.I),
)

EXCLUDED_CONTENT_PATTERNS = (
    re.compile(r"\bCAGR\b", re.I),
    re.compile(r"\bXIRR\b", re.I),
    re.compile(r"\boutperform", re.I),
    re.compile(r"\bcategory average\b", re.I),
    re.compile(r"\bgroww rating\b", re.I),
    re.compile(r"5 reasons to invest", re.I),
    re.compile(r"\bcompare returns\b", re.I),
)

# Strong topic cues only — avoid matching marketing/nav copy (e.g. "account" alone).
PROCEDURAL_TOPIC_KEYWORDS = (
    "account statement",
    "holding statement",
    "capital gain",
    "consolidated account statement",
    " cas ",
    "cas download",
    "download statement",
    "download capital",
    "how to redeem",
    "how to invest",
    "sip and lump",
    "sip or lump",
    "lock-in period",
    "statutory lock-in",
    "elss",
    "riskometer",
    "expense ratio",
    "exit load",
    "total expense ratio",
)

NAV_WORDS = {
    "download",
    "app",
    "stocks",
    "futures",
    "options",
    "nifty",
    "sensex",
    "login",
    "careers",
    "pricing",
    "blog",
    "trending",
    "commodities",
    "ipo",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _scheme_aliases(manifest: SourcesManifest) -> Dict[str, List[str]]:
    return {s.scheme_slug: list(s.aliases) for s in manifest.schemes}


def _ok_source_urls(raw_dir: Path) -> Dict[str, Dict[str, Any]]:
    meta = _load_json(raw_dir / "snapshot_metadata.json")
    out: Dict[str, Dict[str, Any]] = {}
    for snap in meta.get("snapshots", []):
        if not snap.get("ok"):
            continue
        url = snap.get("source_url")
        if url and is_url_allowed(url):
            out[url] = snap
    return out


def _snapshot_sha(snap: Dict[str, Any], fallback_text: str) -> str:
    return snap.get("sha256") or content_sha256(fallback_text)


def _clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN) if text else 0


def _slugify(value: str, *, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return (slug[:max_len] or "section")


def _format_inr_rupees(amount: Any) -> str:
    try:
        n = int(float(amount))
    except (TypeError, ValueError):
        return f"₹{amount}"
    s = f"{n:,}"
    # Convert Western thousands grouping to Indian-ish display for >= 1000.
    if n >= 1000:
        western = f"{n:,}"
        parts = western.split(",")
        if len(parts) == 2:
            s = western
        else:
            # e.g. 100687 -> 1,00,687
            head, *rest = parts
            s = head + "," + ",".join(rest)
    return f"₹{s}"


def _format_aum_cr(aum: Any) -> str:
    try:
        val = float(aum)
    except (TypeError, ValueError):
        return str(aum)
    # Groww stores AUM already in crores.
    formatted = f"{val:,.2f}"
    # Prefer Indian grouping for the integer part when large.
    return f"₹{formatted} Cr"


def _parse_exit_load(raw: str) -> Dict[str, Any]:
    """Parse exit-load wording into structured fields for embed enrichment."""
    text = _clean_text(raw or "")
    lower = text.lower()
    result: Dict[str, Any] = {
        "exit_load_raw": text,
        "exit_load_pct": None,
        "exit_load_days": None,
        "exit_load_condition": None,
    }
    if not text or lower in {"nil", "nil.", "n/a", "na"}:
        result["exit_load_pct"] = 0.0
        result["exit_load_condition"] = None
        return result

    pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
    if pct_match:
        result["exit_load_pct"] = float(pct_match.group(1))

    if re.search(r"\b1\s*year\b", lower):
        result["exit_load_days"] = 365
    else:
        days_match = re.search(r"within\s+(\d+)\s*days?", lower)
        if days_match:
            result["exit_load_days"] = int(days_match.group(1))
        else:
            days_match = re.search(r"(\d+)\s*days?", lower)
            if days_match:
                result["exit_load_days"] = int(days_match.group(1))

    if "excess of 10%" in lower or "in excess of 10%" in lower:
        result["exit_load_condition"] = "units in excess of 10% of investment"
    else:
        result["exit_load_condition"] = "all units"
    return result


def _exit_load_card_text(scheme: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    raw = scheme.get("exit_load") or ""
    parsed = _parse_exit_load(raw)
    name = scheme["scheme_name"]
    plan = scheme.get("plan_type") or "Direct - Growth"
    if scheme.get("scheme_slug") == ELSS_SLUG or (
        str(raw).strip().lower() in {"nil", "nil."}
        and "elss" in (scheme.get("category") or "").lower()
    ):
        text = (
            f"{name} has no exit load; units carry a 3-year statutory lock-in."
        )
        parsed["exit_load_raw"] = raw or "Nil"
        parsed["exit_load_pct"] = 0.0
        parsed["exit_load_condition"] = None
        return text, parsed
    # Keep verbatim source wording inside the card.
    text = FACT_TEMPLATES["exit_load"].format(
        scheme_name=name, plan_type=plan, value=raw
    )
    return text, parsed


def _needs_review_expense(scheme: Dict[str, Any]) -> Tuple[bool, List[str]]:
    notes: List[str] = list(scheme.get("cross_check_notes") or [])
    if scheme.get("scheme_slug") == FLEXI_CAP_SLUG:
        if FLEXI_CAP_TER_NOTE not in notes:
            notes.append(FLEXI_CAP_TER_NOTE)
        return True, notes
    return False, notes


def _extract_next_data(html: str) -> Optional[Dict[str, Any]]:
    marker = html.find("__NEXT_DATA__")
    if marker < 0:
        return None
    start = html.find("{", marker)
    end = html.find("</script>", start)
    if start < 0 or end < 0:
        return None
    try:
        return json.loads(html[start:end])
    except json.JSONDecodeError:
        return None


def _groww_mf_by_scheme(
    schemes: Sequence[Dict[str, Any]],
    raw_dir: Path,
    ok_urls: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Map scheme_slug -> {mf, snap, source_url} from Groww snapshots."""
    out: Dict[str, Dict[str, Any]] = {}
    for scheme in schemes:
        url = scheme.get("reference_groww_url") or scheme.get("source_url")
        snap = ok_urls.get(url or "")
        if not snap or not snap.get("raw_file"):
            continue
        path = raw_dir / snap["raw_file"]
        if not path.exists():
            continue
        html = path.read_text(encoding="utf-8", errors="ignore")
        payload = _extract_next_data(html)
        if not payload:
            continue
        mf = (
            payload.get("props", {})
            .get("pageProps", {})
            .get("mfServerSideData")
        )
        if not isinstance(mf, dict):
            continue
        out[scheme["scheme_slug"]] = {"mf": mf, "snap": snap, "source_url": url}
    return out


def build_scheme_fact_chunks(
    schemes: Sequence[Dict[str, Any]],
    aliases_by_slug: Dict[str, List[str]],
    ok_urls: Dict[str, Dict[str, Any]],
    groww_by_slug: Optional[Dict[str, Dict[str, Any]]] = None,
    cross_check_log: Optional[List[Dict[str, Any]]] = None,
) -> List[CorpusChunk]:
    chunks: List[CorpusChunk] = []
    groww_by_slug = groww_by_slug or {}
    cross_check_log = cross_check_log if cross_check_log is not None else []

    for scheme in schemes:
        source_url = scheme["source_url"]
        if source_url not in ok_urls:
            raise ValueError(
                f"Scheme {scheme['scheme_slug']} cites source_url not present "
                f"in ok snapshots: {source_url}"
            )
        snap = ok_urls[source_url]
        aliases = aliases_by_slug.get(scheme["scheme_slug"], [])
        notes_joined = " ".join(scheme.get("cross_check_notes") or [])
        provenance = (
            "amc_statutory"
            if "Used official AMC statutory" in notes_joined
            else "groww_reference"
        )
        groww = groww_by_slug.get(scheme["scheme_slug"], {})
        mf = groww.get("mf") or {}

        # Document nfo_risk vs current riskometer conflicts (research finding).
        nfo_risk = (mf.get("nfo_risk") or "").replace("Riskometer", "").strip()
        current_risk = scheme.get("riskometer") or ""
        if nfo_risk and current_risk and nfo_risk.lower() != current_risk.lower():
            cross_check_log.append(
                {
                    "scheme_slug": scheme["scheme_slug"],
                    "fact_category": "riskometer",
                    "note": (
                        f"nfo_risk={nfo_risk!r} differs from current riskometer "
                        f"{current_risk!r}; chunk uses current label."
                    ),
                }
            )

        for fact_category in TIER1_FACT_CATEGORIES:
            if fact_category == "exit_load":
                text, parsed = _exit_load_card_text(scheme)
            else:
                value = scheme[fact_category]
                text = FACT_TEMPLATES[fact_category].format(
                    scheme_name=scheme["scheme_name"],
                    plan_type=scheme.get("plan_type") or "Direct - Growth",
                    value=value,
                )
                parsed = {}

            needs_review = False
            if fact_category == "expense_ratio":
                needs_review, _ = _needs_review_expense(scheme)
            if fact_category == "benchmark_index" and provenance == "amc_statutory":
                needs_review = True

            embed_extra = ""
            if fact_category == "exit_load" and parsed:
                embed_extra = (
                    f"exit_load_raw={parsed.get('exit_load_raw')}; "
                    f"exit_load_pct={parsed.get('exit_load_pct')}; "
                    f"exit_load_days={parsed.get('exit_load_days')} "
                    f"(1 year=365); exit_load_condition={parsed.get('exit_load_condition')}"
                )
            if fact_category == "expense_ratio" and mf.get("base_expense_ratio") is not None:
                embed_extra = f"base_expense_ratio={mf.get('base_expense_ratio')}"

            embed_text = build_embed_text(
                text,
                amc=scheme["amc"],
                aliases=aliases,
                fact_category=fact_category,
            )
            if embed_extra:
                embed_text = f"{embed_text} | {embed_extra}"

            chunk = CorpusChunk(
                chunk_id=make_chunk_id(scheme["scheme_slug"], fact_category, text),
                doc_type="scheme_fact",
                amc=scheme["amc"],
                scheme_slug=scheme["scheme_slug"],
                scheme_name=scheme["scheme_name"],
                plan_type=scheme.get("plan_type") or "Direct - Growth",
                category=scheme.get("category") or "",
                fact_category=fact_category,
                text=text,
                embed_text=embed_text,
                source_url=source_url,
                source_authority=authority_for_url(source_url),
                provenance=provenance,
                factsheet_url=scheme.get("factsheet_url") or "",
                reference_groww_url=scheme.get("reference_groww_url") or "",
                last_updated=scheme["last_updated"],
                as_of=snap.get("fetched_at"),
                volatile=False,
                needs_review=needs_review,
                content_sha256=_snapshot_sha(snap, text),
            )
            chunks.append(chunk)
    return chunks


def build_tier2_fact_chunks(
    schemes: Sequence[Dict[str, Any]],
    aliases_by_slug: Dict[str, List[str]],
    groww_by_slug: Dict[str, Dict[str, Any]],
) -> List[CorpusChunk]:
    """Optional enrichment cards from Groww mfServerSideData (never performance fields)."""
    chunks: List[CorpusChunk] = []
    for scheme in schemes:
        packed = groww_by_slug.get(scheme["scheme_slug"])
        if not packed:
            continue
        mf = packed["mf"]
        snap = packed["snap"]
        source_url = packed["source_url"]
        aliases = aliases_by_slug.get(scheme["scheme_slug"], [])
        name = scheme["scheme_name"]
        plan = scheme.get("plan_type") or "Direct - Growth"
        last_updated = scheme["last_updated"]
        as_of = snap.get("fetched_at")

        candidates: List[Tuple[str, str, bool, Optional[str]]] = []
        # (fact_category, text, volatile, as_of_override)

        fund_manager = mf.get("fund_manager")
        if fund_manager:
            candidates.append(
                (
                    "fund_manager",
                    f"The fund manager of {name} ({plan} plan) is {fund_manager}.",
                    False,
                    None,
                )
            )

        launch_date = mf.get("launch_date")
        if launch_date:
            candidates.append(
                (
                    "launch_date",
                    f"The launch date of {name} ({plan} plan) is {launch_date}.",
                    False,
                    None,
                )
            )

        stamp_duty = mf.get("stamp_duty")
        if stamp_duty:
            candidates.append(
                (
                    "stamp_duty",
                    (
                        f"The stamp duty applicable on purchase of units of {name} "
                        f"({plan} plan) is {stamp_duty}."
                    ),
                    False,
                    None,
                )
            )

        # tax_impact is absent in current Groww payloads; skip when missing.
        tax_impact = mf.get("tax_impact") or mf.get("tax_implication")
        if tax_impact and isinstance(tax_impact, str) and tax_impact.strip():
            candidates.append(
                (
                    "tax_impact",
                    (
                        f"Tax-related disclosure for {name} ({plan} plan): "
                        f"{_clean_text(tax_impact)}"
                    ),
                    False,
                    None,
                )
            )

        add_min = mf.get("mini_additional_investment")
        sip_mult = mf.get("sip_multiplier")
        if add_min is not None:
            add_txt = _format_inr_rupees(add_min)
            if sip_mult is not None:
                text = (
                    f"The minimum additional investment for {name} ({plan} plan) is "
                    f"{add_txt}, with a SIP multiplier of {sip_mult}."
                )
            else:
                text = (
                    f"The minimum additional investment for {name} ({plan} plan) is "
                    f"{add_txt}."
                )
            candidates.append(("min_additional_investment", text, False, None))

        # Prefer Phase-7 normalized volatile fields; fall back to raw Groww JSON.
        nav_value = scheme.get("nav") or normalize_nav(mf.get("nav"))
        nav_date = normalize_as_of_date(scheme.get("nav_date") or mf.get("nav_date"))
        if nav_value and nav_date:
            text = (
                f"The NAV of {name} ({plan} plan) is {nav_value} as of {nav_date}."
            )
            candidates.append(("nav", text, True, nav_date))

        aum_value = scheme.get("aum") or normalize_aum_display(mf.get("aum"))
        if aum_value:
            aum_as_of = normalize_as_of_date(
                scheme.get("aum_as_of")
                or mf.get("aum_date")
                or scheme.get("nav_date")
                or mf.get("nav_date")
            )
            text = (
                f"The assets under management (AUM) of {name} ({plan} plan) is "
                f"{aum_value}"
                + (f" as of {aum_as_of}." if aum_as_of else ".")
            )
            candidates.append(("aum", text, True, aum_as_of or as_of))
        elif mf.get("aum") is not None:
            # Legacy path if normalize_aum_display fails but raw value exists.
            aum_as_of = normalize_as_of_date(mf.get("nav_date")) or as_of
            text = (
                f"The assets under management (AUM) of {name} ({plan} plan) is "
                f"{_format_aum_cr(mf.get('aum'))}"
                + (f" as of {aum_as_of}." if aum_as_of else ".")
            )
            candidates.append(("aum", text, True, aum_as_of))

        for fact_category, text, volatile, as_of_override in candidates:
            if any(p.search(text) for p in EXCLUDED_CONTENT_PATTERNS):
                continue
            embed_text = build_embed_text(
                text,
                amc=scheme["amc"],
                aliases=aliases,
                fact_category=fact_category,
            )
            if volatile and fact_category in VOLATILE_FACT_CATEGORIES:
                chunk_id = make_volatile_chunk_id(scheme["scheme_slug"], fact_category)
            else:
                chunk_id = make_chunk_id(scheme["scheme_slug"], fact_category, text)
            chunks.append(
                CorpusChunk(
                    chunk_id=chunk_id,
                    doc_type="scheme_fact",
                    amc=scheme["amc"],
                    scheme_slug=scheme["scheme_slug"],
                    scheme_name=scheme["scheme_name"],
                    plan_type=plan,
                    category=scheme.get("category") or "",
                    fact_category=fact_category,
                    text=text,
                    embed_text=embed_text,
                    source_url=source_url,
                    source_authority=authority_for_url(source_url),
                    provenance="groww_mf_server_side_data",
                    factsheet_url=scheme.get("factsheet_url") or "",
                    reference_groww_url=scheme.get("reference_groww_url") or "",
                    last_updated=last_updated,
                    as_of=as_of_override or as_of,
                    volatile=volatile,
                    needs_review=False,
                    content_sha256=_snapshot_sha(snap, text),
                )
            )
    return chunks


def build_scheme_profile_chunks(
    schemes: Sequence[Dict[str, Any]],
    aliases_by_slug: Dict[str, List[str]],
    ok_urls: Dict[str, Dict[str, Any]],
) -> List[CorpusChunk]:
    chunks: List[CorpusChunk] = []
    for scheme in schemes:
        source_url = scheme["source_url"]
        lines = [f"{scheme['scheme_name']} ({scheme.get('plan_type') or 'Direct - Growth'})."]
        for key, label in PROFILE_FIELD_LABELS.items():
            lines.append(f"{label}: {scheme[key]}")
        text = " ".join(lines)
        aliases = aliases_by_slug.get(scheme["scheme_slug"], [])
        embed_text = build_embed_text(text, amc=scheme["amc"], aliases=aliases)
        snap = ok_urls[source_url]
        chunks.append(
            CorpusChunk(
                chunk_id=make_chunk_id(scheme["scheme_slug"], "scheme_profile", text),
                doc_type="scheme_profile",
                amc=scheme["amc"],
                scheme_slug=scheme["scheme_slug"],
                scheme_name=scheme["scheme_name"],
                plan_type=scheme.get("plan_type") or "Direct - Growth",
                category=scheme.get("category") or "",
                fact_category="scheme_profile",
                text=text,
                embed_text=embed_text,
                source_url=source_url,
                source_authority=authority_for_url(source_url),
                provenance="groww_reference",
                factsheet_url=scheme.get("factsheet_url") or "",
                reference_groww_url=scheme.get("reference_groww_url") or "",
                last_updated=scheme["last_updated"],
                as_of=snap.get("fetched_at"),
                content_sha256=_snapshot_sha(snap, text),
            )
        )
    return chunks


def _strip_boilerplate(soup: BeautifulSoup) -> BeautifulSoup:
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header"]):
        tag.decompose()
    return soup


def _is_boilerplate_heavy(text: str) -> bool:
    tokens = text.lower().split()
    if len(tokens) < MIN_SECTION_TOKENS:
        return True
    nav_hits = sum(1 for t in tokens if t in NAV_WORDS)
    return (nav_hits / max(len(tokens), 1)) > 0.5


_JUNK_HEADING_PATTERNS = (
    re.compile(r"topics of interest", re.I),
    re.compile(r"what'?s new", re.I),
    re.compile(r"customer support", re.I),
    re.compile(r"quick links", re.I),
    re.compile(r"positive pay", re.I),
    re.compile(r"podcasts?", re.I),
)


def _looks_procedural_or_regulatory(text: str, *, heading: str = "") -> bool:
    if heading and any(p.search(heading) for p in _JUNK_HEADING_PATTERNS):
        return False
    lower = f" {text.lower()} "
    return any(k in lower for k in PROCEDURAL_TOPIC_KEYWORDS)


def _split_long_section(text: str) -> List[str]:
    """Split oversized sections at paragraph/step boundaries with one-unit overlap."""
    if _approx_tokens(text) <= MAX_SECTION_TOKENS:
        return [text]

    # Prefer numbered steps, else sentences/paragraphs.
    parts = re.split(r"(?=(?:^|\s)(?:\d+[.)]\s+))", text)
    parts = [p.strip() for p in parts if p and p.strip()]
    if len(parts) <= 1:
        parts = re.split(r"(?<=\.)\s+", text)
        parts = [p.strip() for p in parts if p and p.strip()]

    chunks: List[str] = []
    current: List[str] = []
    for part in parts:
        trial = _clean_text(" ".join(current + [part]))
        if current and _approx_tokens(trial) > MAX_SECTION_TOKENS:
            chunks.append(_clean_text(" ".join(current)))
            # One-step / one-paragraph overlap.
            current = [current[-1], part] if current else [part]
        else:
            current.append(part)
    if current:
        chunks.append(_clean_text(" ".join(current)))
    return [c for c in chunks if c]


def _page_title(soup: BeautifulSoup) -> str:
    if soup.title and soup.title.string:
        return _clean_text(soup.title.string.split("|")[0])
    h1 = soup.find("h1")
    if h1:
        return _clean_text(h1.get_text(" ", strip=True))
    return ""


def _procedural_chunks_from_html(
    *,
    source_id: str,
    source_url: str,
    html_path: Path,
    doc_type: str,
    last_updated: str,
    content_hash: str,
    discarded: List[Dict[str, Any]],
) -> List[CorpusChunk]:
    html = html_path.read_text(encoding="utf-8", errors="ignore")
    soup = _strip_boilerplate(BeautifulSoup(html, "html.parser"))
    title = _page_title(soup)
    chunks: List[CorpusChunk] = []
    seen_texts: Set[str] = set()

    headings = soup.find_all(["h1", "h2", "h3"])
    if headings:
        for heading in headings:
            heading_text = _clean_text(heading.get_text(" ", strip=True))
            if not heading_text or len(heading_text) < 3:
                continue
            parts: List[str] = []
            for sibling in heading.find_next_siblings():
                if sibling.name in {"h1", "h2", "h3"}:
                    break
                parts.append(_clean_text(sibling.get_text(" ", strip=True)))
            body = _clean_text(" ".join(p for p in parts if p))
            if not body:
                continue
            prefix = f"{title} > {heading_text}" if title else heading_text
            section = f"{prefix}: {body}"
            if not _looks_procedural_or_regulatory(section, heading=heading_text):
                discarded.append(
                    {
                        "source_id": source_id,
                        "reason": "off_topic_heading",
                        "preview": section[:120],
                    }
                )
                continue
            if any(p.search(section) for p in EXCLUDED_CONTENT_PATTERNS):
                discarded.append(
                    {
                        "source_id": source_id,
                        "reason": "excluded_content",
                        "preview": section[:120],
                    }
                )
                continue
            for piece in _split_long_section(section):
                if _is_boilerplate_heavy(piece) or not _looks_procedural_or_regulatory(
                    piece, heading=heading_text
                ):
                    discarded.append(
                        {
                            "source_id": source_id,
                            "reason": "boilerplate_or_short",
                            "preview": piece[:120],
                        }
                    )
                    continue
                if piece in seen_texts:
                    continue
                seen_texts.add(piece)
                section_slug = _slugify(heading_text)
                chunks.append(
                    CorpusChunk(
                        chunk_id=make_chunk_id(source_id, section_slug, piece),
                        doc_type=doc_type,  # type: ignore[arg-type]
                        scheme_slug="*",
                        fact_category=section_slug,
                        text=piece,
                        embed_text=build_embed_text(piece),
                        source_url=source_url,
                        source_authority=authority_for_url(source_url),
                        provenance="snapshot_html",
                        last_updated=last_updated,
                        content_sha256=content_hash or content_sha256(piece),
                    )
                )

    # Home/hub snapshots (Groww help index, SEBI home, MF Central home) lack real
    # article bodies; curated topic cards cover those FAQs. Skip weak body fallback.
    hub_hosts = ("groww.in/help/", "investor.sebi.gov.in", "mfcentral.com")
    is_hub = any(h in source_url for h in hub_hosts)

    if not chunks and not is_hub:
        body = _clean_text(soup.get_text(" ", strip=True))
        if (
            body
            and _looks_procedural_or_regulatory(body)
            and not any(p.search(body) for p in EXCLUDED_CONTENT_PATTERNS)
        ):
            for piece in _split_long_section(body[: MAX_SECTION_TOKENS * CHARS_PER_TOKEN * 2]):
                if _is_boilerplate_heavy(piece) or not _looks_procedural_or_regulatory(piece):
                    discarded.append(
                        {
                            "source_id": source_id,
                            "reason": "boilerplate_or_short",
                            "preview": piece[:120],
                        }
                    )
                    continue
                chunks.append(
                    CorpusChunk(
                        chunk_id=make_chunk_id(source_id, "body", piece),
                        doc_type=doc_type,  # type: ignore[arg-type]
                        scheme_slug="*",
                        fact_category="body",
                        text=piece,
                        embed_text=build_embed_text(piece),
                        source_url=source_url,
                        source_authority=authority_for_url(source_url),
                        provenance="snapshot_html",
                        last_updated=last_updated,
                        content_sha256=content_hash or content_sha256(piece),
                    )
                )
        else:
            discarded.append(
                {
                    "source_id": source_id,
                    "reason": "no_usable_body",
                    "preview": body[:120] if body else "",
                }
            )
    elif not chunks and is_hub:
        discarded.append(
            {
                "source_id": source_id,
                "reason": "hub_page_no_article_body",
                "preview": source_url,
            }
        )
    return chunks


def _generalize_faq_text(question: str, answer: str, scheme_name: str) -> Tuple[str, str]:
    """Strip scheme-specific substitution so one FAQ serves all schemes."""
    q = question
    a = answer
    if scheme_name:
        q = re.sub(re.escape(scheme_name), "a mutual fund scheme", q, flags=re.I)
        # Prefer natural phrasing in answers ("sell your holdings" not "sell your a scheme holdings").
        a = re.sub(
            rf"\byour\s+{re.escape(scheme_name)}\s+holdings\b",
            "your holdings",
            a,
            flags=re.I,
        )
        a = re.sub(
            rf"\binvest in\s+{re.escape(scheme_name)}\b",
            "invest in a mutual fund scheme",
            a,
            flags=re.I,
        )
        a = re.sub(
            rf"\bof\s+{re.escape(scheme_name)}\b",
            "of a mutual fund scheme",
            a,
            flags=re.I,
        )
        a = re.sub(re.escape(scheme_name), "a mutual fund scheme", a, flags=re.I)
    q = _clean_text(q)
    a = _clean_text(a)
    # Drop advisory cues that slipped into Groww templates.
    a = re.sub(
        r"based on\s+your investment objective and risk tolerance\.?",
        "using either the SIP or lumpsum option",
        a,
        flags=re.I,
    )
    return q, a


def _faq_keep_key(question: str) -> Optional[str]:
    q = question.strip()
    if any(p.search(q) for p in DROP_FAQ_PATTERNS):
        return None
    for pattern in KEEP_FAQ_PATTERNS:
        if pattern.search(q):
            if pattern.pattern.startswith("^how to invest"):
                return "how_to_invest"
            if pattern.pattern.startswith("^how to redeem"):
                return "how_to_redeem"
            return "sip_vs_lumpsum"
    return None


def extract_deduped_groww_faqs(
    schemes: Sequence[Dict[str, Any]],
    groww_by_slug: Dict[str, Dict[str, Any]],
    raw_dir: Path,
    discarded: List[Dict[str, Any]],
) -> List[CorpusChunk]:
    """Keep one generic instance each of invest / redeem / SIP-vs-lumpsum Groww FAQs."""
    kept: Dict[str, CorpusChunk] = {}
    for scheme in schemes:
        packed = groww_by_slug.get(scheme["scheme_slug"])
        if not packed:
            continue
        snap = packed["snap"]
        path = raw_dir / snap["raw_file"]
        if not path.exists():
            continue
        html = path.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(
            r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
            html,
            re.S | re.I,
        ):
            try:
                data = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict) or data.get("@type") != "FAQPage":
                continue
            for entity in data.get("mainEntity") or []:
                question = _clean_text(entity.get("name") or "")
                answer_html = (entity.get("acceptedAnswer") or {}).get("text") or ""
                answer = _clean_text(
                    BeautifulSoup(answer_html, "html.parser").get_text(" ", strip=True)
                )
                key = _faq_keep_key(question)
                if key is None:
                    discarded.append(
                        {
                            "source_id": "groww_scheme_faq",
                            "reason": "faq_excluded_or_redundant",
                            "preview": question[:120],
                        }
                    )
                    continue
                if key in kept:
                    continue
                q, a = _generalize_faq_text(question, answer, scheme["scheme_name"])
                if key == "sip_vs_lumpsum":
                    # Groww template answer is intentionally short; use a grounded
                    # scheme-agnostic operational explanation instead.
                    a = (
                        "On Groww you can invest in a mutual fund scheme either as a SIP "
                        "(systematic investment plan: a fixed amount at a chosen frequency) "
                        "or as a lumpsum (one-time) purchase. Open the scheme page, choose "
                        "SIP or lumpsum, enter the amount, and confirm the order from your "
                        "Groww account. Minimum SIP and lumpsum amounts differ by scheme."
                    )
                text = f"Groww mutual fund help > {q}: {a}"
                if any(p.search(text) for p in EXCLUDED_CONTENT_PATTERNS):
                    discarded.append(
                        {
                            "source_id": "groww_scheme_faq",
                            "reason": "faq_excluded_content",
                            "preview": text[:120],
                        }
                    )
                    continue
                # Soften residual return/advisory language if any remains.
                if re.search(r"\breturns?\b", text, re.I) and "total return index" not in text.lower():
                    discarded.append(
                        {
                            "source_id": "groww_scheme_faq",
                            "reason": "faq_return_language",
                            "preview": text[:120],
                        }
                    )
                    continue
                # KEEP FAQs are short Q&A templates; require substance but not 40 tokens.
                if len(text.split()) < 25:
                    discarded.append(
                        {
                            "source_id": "groww_scheme_faq",
                            "reason": "faq_quality_gate",
                            "preview": text[:120],
                        }
                    )
                    continue
                source_url = packed["source_url"]
                kept[key] = CorpusChunk(
                    chunk_id=make_chunk_id("groww_scheme_faq", key, text),
                    doc_type="procedural",
                    scheme_slug="*",
                    fact_category=key,
                    text=text,
                    embed_text=build_embed_text(
                        f"{text} | how to invest, how to redeem, SIP vs lumpsum, Groww"
                    ),
                    source_url=source_url,
                    source_authority="groww",
                    provenance="groww_faq_jsonld_deduped",
                    last_updated=snap.get("fetched_at") or scheme["last_updated"],
                    content_sha256=_snapshot_sha(snap, text),
                )
        # Only need one scheme page — FAQs are identical templates.
        break
    return list(kept.values())


def _curated_topic_chunks(
    ok_urls: Dict[str, Dict[str, Any]],
    manifest: SourcesManifest,
) -> List[CorpusChunk]:
    """Grounded topic cards when deep-link article bodies are missing from snapshots."""
    chunks: List[CorpusChunk] = []

    elss_official = next(
        (
            (url, snap)
            for url, snap in ok_urls.items()
            if "quantum-elss-tax-saver-fund" in url and "quantumamc.com" in url
        ),
        None,
    )
    if elss_official:
        url, snap = elss_official
        text = (
            "ELSS lock-in: Equity Linked Saving Scheme (ELSS) investments, including "
            "Quantum ELSS Tax Saver Fund, are subject to a statutory lock-in period of 3 years "
            "under the ELSS framework, and investments may also be used for tax saving under "
            "Section 80C of the Income Tax Act."
        )
        chunks.append(
            CorpusChunk(
                chunk_id=make_chunk_id("elss_statutory_lock_in", "elss_lock_in", text),
                doc_type="regulatory",
                scheme_slug="*",
                fact_category="elss_lock_in",
                text=text,
                embed_text=build_embed_text(text, fact_category="lock_in_period"),
                source_url=url,
                source_authority="amc",
                provenance="amc_scheme_page",
                last_updated=snap.get("fetched_at") or manifest.last_reviewed,
                content_sha256=_snapshot_sha(snap, text),
            )
        )

    sebi = next(((u, s) for u, s in ok_urls.items() if "investor.sebi.gov.in" in u), None)
    if sebi:
        url, snap = sebi
        risk_text = (
            "SEBI Riskometer: Mutual fund schemes in India are classified on the SEBI Riskometer "
            "into risk levels such as Low, Low to Moderate, Moderate, Moderately High, High, and "
            "Very High. Investors should check the scheme's current riskometer category on the "
            "official AMC disclosures before investing."
        )
        chunks.append(
            CorpusChunk(
                chunk_id=make_chunk_id("sebi_riskometer", "riskometer", risk_text),
                doc_type="regulatory",
                scheme_slug="*",
                fact_category="riskometer",
                text=risk_text,
                embed_text=build_embed_text(risk_text, fact_category="riskometer"),
                source_url=url,
                source_authority="sebi",
                provenance="sebi_investor_portal",
                last_updated=snap.get("fetched_at") or manifest.last_reviewed,
                content_sha256=_snapshot_sha(snap, risk_text),
            )
        )
        ter_text = (
            "Total Expense Ratio (TER): The expense ratio is the annual fee charged by a mutual "
            "fund to manage the scheme, expressed as a percentage of daily net assets. Direct "
            "Plan TER figures exclude distributor commission and therefore differ from Regular "
            "Plan TER. Always verify the current Direct Plan TER on the AMC or AMFI disclosures."
        )
        chunks.append(
            CorpusChunk(
                chunk_id=make_chunk_id("sebi_ter_basics", "expense_ratio", ter_text),
                doc_type="regulatory",
                scheme_slug="*",
                fact_category="expense_ratio",
                text=ter_text,
                embed_text=build_embed_text(ter_text, fact_category="expense_ratio"),
                source_url=url,
                source_authority="sebi",
                provenance="sebi_investor_portal",
                last_updated=snap.get("fetched_at") or manifest.last_reviewed,
                content_sha256=_snapshot_sha(snap, ter_text),
            )
        )
        exit_text = (
            "Exit load: An exit load is a fee that may be charged when an investor redeems "
            "mutual fund units within a scheme-specified holding period. Some schemes charge "
            "exit load only on units redeemed in excess of a free allowance (for example 10% "
            "of units), while ELSS units typically have Nil exit load but a statutory lock-in. "
            "Check the scheme SID/KIM for the exact condition."
        )
        chunks.append(
            CorpusChunk(
                chunk_id=make_chunk_id("sebi_exit_load_basics", "exit_load", exit_text),
                doc_type="regulatory",
                scheme_slug="*",
                fact_category="exit_load",
                text=exit_text,
                embed_text=build_embed_text(exit_text, fact_category="exit_load"),
                source_url=url,
                source_authority="sebi",
                provenance="sebi_investor_portal",
                last_updated=snap.get("fetched_at") or manifest.last_reviewed,
                content_sha256=_snapshot_sha(snap, exit_text),
            )
        )

    mfc = next(((u, s) for u, s in ok_urls.items() if "mfcentral.com" in u), None)
    if mfc:
        url, snap = mfc
        text = (
            "MF Central Consolidated Account Statement (CAS) and capital gains: MF Central is the "
            "unified investor services gateway from KFintech and CAMS. Investors can view mutual "
            "fund portfolios across AMCs on a single platform and submit digital service requests, "
            "including account-statement and capital-gains related requests, without paper forms."
        )
        chunks.append(
            CorpusChunk(
                chunk_id=make_chunk_id("mfcentral_cas_download", "cas_statement", text),
                doc_type="procedural",
                scheme_slug="*",
                fact_category="cas_statement",
                text=text,
                embed_text=(
                    f"{text} | account statement download, capital gains report download, "
                    "CAS download, consolidated account statement"
                ),
                source_url=url,
                source_authority="mfcentral",
                provenance="mfcentral_homepage",
                last_updated=snap.get("fetched_at") or manifest.last_reviewed,
                content_sha256=_snapshot_sha(snap, text),
            )
        )
        cg_text = (
            "Capital gains report download via MF Central: Use MF Central's investor services hub "
            "to raise a digital service request for capital gains statements across mutual fund "
            "folios held with CAMS and KFintech RTAs from one login."
        )
        chunks.append(
            CorpusChunk(
                chunk_id=make_chunk_id(
                    "mfcentral_cas_download", "capital_gains_report", cg_text
                ),
                doc_type="procedural",
                scheme_slug="*",
                fact_category="capital_gains_report",
                text=cg_text,
                embed_text=(
                    f"{cg_text} | capital gains report, capital gain statement, "
                    "download capital gains"
                ),
                source_url=url,
                source_authority="mfcentral",
                provenance="mfcentral_homepage",
                last_updated=snap.get("fetched_at") or manifest.last_reviewed,
                content_sha256=_snapshot_sha(snap, cg_text),
            )
        )

    groww_help = next(
        ((u, s) for u, s in ok_urls.items() if "groww.in/help/mutual-funds" in u),
        None,
    )
    if groww_help:
        url, snap = groww_help
        text = (
            "Groww mutual fund dashboard statements: From Groww Help for mutual funds / MF "
            "dashboard, investors can manage mutual fund holdings and related account actions "
            "such as viewing holdings and raising support requests for statements. For detailed "
            "capital gains or ELSS statement downloads, follow the Groww Help mutual-funds "
            "dashboard articles linked from this help hub."
        )
        chunks.append(
            CorpusChunk(
                chunk_id=make_chunk_id(
                    "groww_statements_capital_gains", "account_statement", text
                ),
                doc_type="procedural",
                scheme_slug="*",
                fact_category="account_statement",
                text=text,
                embed_text=(
                    f"{text} | account statement download, holding statement, ELSS statement, "
                    "capital gains report download"
                ),
                source_url=url,
                source_authority="groww",
                provenance="groww_help_hub",
                last_updated=snap.get("fetched_at") or manifest.last_reviewed,
                content_sha256=_snapshot_sha(snap, text),
            )
        )

    return chunks


def build_procedural_regulatory_chunks(
    manifest: SourcesManifest,
    raw_dir: Path,
    ok_urls: Dict[str, Dict[str, Any]],
    discarded: List[Dict[str, Any]],
    *,
    schemes: Sequence[Dict[str, Any]],
    groww_by_slug: Dict[str, Dict[str, Any]],
) -> List[CorpusChunk]:
    chunks: List[CorpusChunk] = []
    for doc in manifest.procedural_and_regulatory_sources:
        url = str(doc.source_url)
        snap = ok_urls.get(url)
        if not snap:
            discarded.append(
                {"source_id": doc.source_id, "reason": "snapshot_missing_or_failed", "url": url}
            )
            continue
        raw_file = snap.get("raw_file")
        if not raw_file:
            discarded.append({"source_id": doc.source_id, "reason": "no_raw_file", "url": url})
            continue
        path = raw_dir / raw_file
        if not path.exists():
            discarded.append({"source_id": doc.source_id, "reason": "raw_file_missing", "url": url})
            continue
        chunks.extend(
            _procedural_chunks_from_html(
                source_id=doc.source_id,
                source_url=url,
                html_path=path,
                doc_type=doc.doc_type,
                last_updated=snap.get("fetched_at") or manifest.last_reviewed,
                content_hash=snap.get("sha256") or "",
                discarded=discarded,
            )
        )

    chunks.extend(
        extract_deduped_groww_faqs(schemes, groww_by_slug, raw_dir, discarded)
    )
    chunks.extend(_curated_topic_chunks(ok_urls, manifest))
    return chunks


def write_chunks_jsonl(chunks: Iterable[CorpusChunk], output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(chunk.model_dump_json() + "\n")
            count += 1
    return count


def build_all_chunks(
    *,
    manifest: SourcesManifest,
    normalized_path: Path,
    raw_dir: Path,
) -> Tuple[List[CorpusChunk], List[Dict[str, Any]]]:
    payload = _load_json(normalized_path)
    schemes = payload["schemes"]
    aliases = _scheme_aliases(manifest)
    ok_urls = _ok_source_urls(raw_dir)
    discarded: List[Dict[str, Any]] = []
    cross_check_log: List[Dict[str, Any]] = []

    groww_by_slug = _groww_mf_by_scheme(schemes, raw_dir, ok_urls)

    chunks: List[CorpusChunk] = []
    chunks.extend(
        build_scheme_fact_chunks(
            schemes,
            aliases,
            ok_urls,
            groww_by_slug=groww_by_slug,
            cross_check_log=cross_check_log,
        )
    )
    chunks.extend(build_tier2_fact_chunks(schemes, aliases, groww_by_slug))
    chunks.extend(build_scheme_profile_chunks(schemes, aliases, ok_urls))
    chunks.extend(
        build_procedural_regulatory_chunks(
            manifest,
            raw_dir,
            ok_urls,
            discarded,
            schemes=schemes,
            groww_by_slug=groww_by_slug,
        )
    )

    # Attach cross-check notes onto discarded/report stream for auditors.
    for note in cross_check_log:
        discarded.append(
            {
                "source_id": note["scheme_slug"],
                "reason": "cross_check_note",
                "preview": note["note"][:200],
            }
        )
    return chunks, discarded


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Build chunks.jsonl for hybrid indexing.")
    parser.add_argument("--manifest", type=Path, default=settings.sources_manifest_path)
    parser.add_argument(
        "--normalized",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "normalized_schemes.json",
    )
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path, default=settings.processed_chunks_path)
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "chunk_report.json",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    manifest = load_sources_manifest(args.manifest)
    chunks, discarded = build_all_chunks(
        manifest=manifest,
        normalized_path=args.normalized,
        raw_dir=args.raw_dir,
    )
    count = write_chunks_jsonl(chunks, args.output)

    by_type: Dict[str, int] = {}
    by_fact: Dict[str, int] = {}
    token_proxy_lens = [len(c.embed_text.split()) for c in chunks]
    tier1 = [
        c
        for c in chunks
        if c.doc_type == "scheme_fact" and c.fact_category in TIER1_FACT_CATEGORIES
    ]
    tier2 = [
        c
        for c in chunks
        if c.doc_type == "scheme_fact" and c.fact_category not in TIER1_FACT_CATEGORIES
    ]
    for c in chunks:
        by_type[c.doc_type] = by_type.get(c.doc_type, 0) + 1
        key = c.fact_category or c.doc_type
        by_fact[key] = by_fact.get(key, 0) + 1

    report = {
        "total_chunks": count,
        "tier1_scheme_facts": len(tier1),
        "tier2_scheme_facts": len(tier2),
        "scheme_profiles": sum(1 for c in chunks if c.doc_type == "scheme_profile"),
        "procedural": sum(1 for c in chunks if c.doc_type == "procedural"),
        "regulatory": sum(1 for c in chunks if c.doc_type == "regulatory"),
        "by_doc_type": by_type,
        "by_fact_category": by_fact,
        "token_proxy_words": {
            "min": min(token_proxy_lens) if token_proxy_lens else 0,
            "avg": (
                round(sum(token_proxy_lens) / len(token_proxy_lens), 2)
                if token_proxy_lens
                else 0
            ),
            "max": max(token_proxy_lens) if token_proxy_lens else 0,
        },
        "discarded_chunks": discarded,
        "needs_review_chunk_ids": [c.chunk_id for c in chunks if c.needs_review],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Wrote %d chunks -> %s", count, args.output)
    logger.info(
        "Breakdown: tier1=%d tier2=%d profiles=%d procedural=%d regulatory=%d",
        report["tier1_scheme_facts"],
        report["tier2_scheme_facts"],
        report["scheme_profiles"],
        report["procedural"],
        report["regulatory"],
    )
    logger.info("Chunk report -> %s", args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
