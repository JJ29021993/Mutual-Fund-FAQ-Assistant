"""Phase 1 (Task 2+): Structured Extraction, Normalization, and Index Preparation.

Parses downloaded HTML snapshots (BeautifulSoup4) and official AMC PDF
disclosures (pdfplumber) from `data/raw/` into verified, normalized
Direct-Growth scheme fact records (`data/processed/normalized_schemes.json`).

Strictly enforces:
- Direct Plan - Growth Option verification (never mixing Regular / IDCW figures).
- Zero extraction of performance returns, CAGR, XIRR, or star/advisory ratings.
- Allowlisted source URLs and ISO `YYYY-MM-DD` `last_updated` dates.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence  # Dict used by build_hybrid_index

import pdfplumber
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings, is_url_allowed  # noqa: E402
from backend.app.manifest_schema import SchemeSource, SourcesManifest, load_sources_manifest  # noqa: E402

logger = logging.getLogger("build_index")

VALID_SEBI_RISKOMETER_LEVELS = (
    "Low to Moderate",
    "Moderately High",
    "Very High",
    "Moderate",
    "High",
    "Low",
)

# Official SEBI-filed Tier-1 benchmark for schemes whose reference Groww JSON omits benchmark_name
OFFICIAL_STATUTORY_BENCHMARK_OVERRIDES: Dict[str, str] = {
    "quantum-multi-asset-allocation-fund-direct-growth": (
        "CRISIL Dynamic Bond A-III Index (40%) + CRISIL Liquid Debt A-I Index (25%) + "
        "NIFTY 50 TRI (20%) + Domestic Price of Gold (15%)"
    ),
}


class PlanMismatchError(ValueError):
    """Raised when extracted scheme data belongs to Regular Plan or IDCW instead of Direct Growth."""


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


_AS_OF_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d-%b-%Y",
    "%d-%B-%Y",
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%b %d, %Y",
    "%B %d, %Y",
)


def normalize_as_of_date(raw_value: Any) -> Optional[str]:
    """Normalize source dates (e.g. ``27-Nov-2026``) to ``YYYY-MM-DD``."""
    if raw_value is None:
        return None
    text = _clean_whitespace(str(raw_value))
    if not text:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return text
    for fmt in _AS_OF_DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def normalize_nav(raw_value: Any) -> Optional[str]:
    """Normalize published NAV point value (e.g. 232.014 -> ``₹232.014``)."""
    if raw_value is None or raw_value == "":
        return None
    try:
        num = float(str(raw_value).replace(",", "").replace("₹", "").strip())
    except (TypeError, ValueError):
        return None
    if num <= 0:
        return None
    formatted = f"{num:.4f}".rstrip("0").rstrip(".")
    if "." not in formatted:
        formatted = f"{num:.2f}"
    return f"₹{formatted}"


def normalize_aum_display(raw_value: Any) -> Optional[str]:
    """Normalize Groww AUM (already in crores) to a display string."""
    if raw_value is None or raw_value == "":
        return None
    try:
        val = float(str(raw_value).replace(",", "").replace("₹", "").strip())
    except (TypeError, ValueError):
        return None
    if val < 0:
        return None
    return f"₹{val:,.2f} Cr"


class SchemeFactRecord(BaseModel):
    """Normalized factual record for a single Direct Growth mutual fund scheme."""

    scheme_slug: str
    scheme_name: str
    amc: str
    plan_type: str = "Direct - Growth"
    category: str
    expense_ratio: str
    exit_load: str
    min_sip: str
    min_lumpsum: str
    lock_in_period: str
    riskometer: str
    benchmark_index: str
    investment_objective: str
    source_url: str
    factsheet_url: str
    reference_groww_url: str
    last_updated: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    # Phase 7 volatile fields (facts-only; never returns/ratings).
    nav: Optional[str] = None
    nav_date: Optional[str] = None
    aum: Optional[str] = None
    aum_as_of: Optional[str] = None
    portfolio_date: Optional[str] = None
    cross_check_notes: List[str] = Field(default_factory=list)

    @field_validator("source_url", "factsheet_url", "reference_groww_url")
    @classmethod
    def validate_allowed_urls(cls, value: str) -> str:
        if not is_url_allowed(value):
            raise ValueError(f"Disallowed URL in SchemeFactRecord: {value}")
        return value

    @field_validator("nav_date", "aum_as_of", "portfolio_date", mode="before")
    @classmethod
    def normalize_optional_iso_dates(cls, value: Any) -> Any:
        if value is None or value == "":
            return None
        normalized = normalize_as_of_date(value)
        if normalized is None:
            raise ValueError(f"Expected YYYY-MM-DD (or parseable date), got {value!r}")
        return normalized


def assert_direct_growth_plan(
    *,
    scheme_name: str,
    plan_type: Optional[str] = None,
    option_type: Optional[str] = None,
) -> None:
    """Verify the extracted record is strictly Direct Plan - Growth Option."""
    combined = f"{scheme_name} {plan_type or ''} {option_type or ''}".lower()

    if "regular" in combined:
        raise PlanMismatchError(
            f"Rejected Regular Plan record for '{scheme_name}' (plan_type={plan_type!r})."
        )
    if any(token in combined for token in ("idcw", "dividend", "payout", "reinvestment")):
        raise PlanMismatchError(
            f"Rejected IDCW/Dividend record for '{scheme_name}' (option_type={option_type!r})."
        )
    if "direct" not in combined:
        raise PlanMismatchError(
            f"Could not verify Direct Plan for '{scheme_name}' (plan_type={plan_type!r})."
        )
    if "growth" not in combined:
        raise PlanMismatchError(
            f"Could not verify Growth Option for '{scheme_name}' (option_type={option_type!r})."
        )


def normalize_expense_ratio(raw_value: Any) -> Optional[str]:
    """Normalize TER into a clean percentage string (e.g., '0.73%')."""
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    match = re.search(r"(\d+(?:\.\d+)?)\s*%?", text)
    if not match:
        return None
    num = float(match.group(1))
    if num <= 0 or num > 5.0:
        return None
    return f"{num:.2f}%"


def normalize_currency_amount(raw_value: Any) -> Optional[str]:
    """Normalize INR investment thresholds (e.g., 100 -> '₹100')."""
    if raw_value is None:
        return None
    text = str(raw_value).replace(",", "").strip()
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if not match:
        return None
    amount = float(match.group(1))
    if amount.is_integer():
        return f"₹{int(amount)}"
    return f"₹{amount:.2f}"


def normalize_exit_load(raw_value: Any) -> str:
    """Normalize exit load text while preserving exact percentages and holding windows."""
    if raw_value is None:
        return "Nil"
    text = _clean_whitespace(str(raw_value))
    if not text or text.lower() in {"nil", "none", "n/a", "na", "0", "0%", "no exit load"}:
        return "Nil"
    if not text.endswith("."):
        text += "."
    return text


def normalize_lock_in(raw_lock_in: Any, *, category: str, scheme_name: str) -> str:
    """Normalize lock-in period (3 years for ELSS; Nil / No lock-in for open-ended non-ELSS)."""
    is_elss = "elss" in category.lower() or "elss" in scheme_name.lower()

    if isinstance(raw_lock_in, dict):
        years = raw_lock_in.get("years") or 0
        months = raw_lock_in.get("months") or 0
        days = raw_lock_in.get("days") or 0
        if years:
            suffix = " (statutory ELSS lock-in)" if is_elss else ""
            unit = "year" if years == 1 else "years"
            return f"{int(years)} {unit}{suffix}"
        if months:
            return f"{int(months)} months"
        if days:
            return f"{int(days)} days"

    if isinstance(raw_lock_in, str) and raw_lock_in.strip():
        cleaned = _clean_whitespace(raw_lock_in)
        if cleaned.lower() not in {"nil", "none", "no lock-in", "n/a"}:
            return cleaned

    if is_elss:
        return "3 years (statutory ELSS lock-in)"
    return "Nil (No lock-in period)"


def normalize_riskometer(
    *,
    meta_desc: Optional[str] = None,
    nfo_risk: Optional[str] = None,
    raw_text: Optional[str] = None,
) -> Optional[str]:
    """Extract canonical SEBI Riskometer tier, preferring current disclosure over legacy NFO risk."""
    candidates: List[str] = []
    if meta_desc:
        m = re.search(r"Risk\s+is\s+([A-Za-z\s]+?)(?:\.|$|,)", meta_desc, flags=re.IGNORECASE)
        if m:
            candidates.append(m.group(1).strip())
    if raw_text:
        m = re.search(
            r"(?:riskometer|risk\s+level)\s*[:\-]?\s*(Low to Moderate|Moderately High|Very High|Moderate|High|Low)",
            raw_text,
            flags=re.IGNORECASE,
        )
        if m:
            candidates.append(m.group(1).strip())
    if nfo_risk:
        candidates.append(re.sub(r"\s*riskometer\s*", "", nfo_risk, flags=re.IGNORECASE).strip())

    for cand in candidates:
        cand_lower = cand.lower()
        for level in VALID_SEBI_RISKOMETER_LEVELS:
            if level.lower() in cand_lower:
                return level
    return None


def parse_groww_scheme_html(
    html_text: str,
    scheme_meta: SchemeSource,
) -> Dict[str, Any]:
    """Parse Groww reference HTML snapshot using BeautifulSoup4 (strictly facts-only)."""
    soup = BeautifulSoup(html_text, "html.parser")
    next_data_tag = soup.find("script", id="__NEXT_DATA__")

    extracted: Dict[str, Any] = {}
    if next_data_tag and next_data_tag.string:
        payload = json.loads(next_data_tag.string)
        mf = payload.get("props", {}).get("pageProps", {}).get("mfServerSideData") or {}
        if mf:
            scheme_name = mf.get("scheme_name") or scheme_meta.scheme_name
            plan_type = mf.get("plan_type")
            scheme_type = mf.get("scheme_type")
            assert_direct_growth_plan(
                scheme_name=scheme_name,
                plan_type=plan_type,
                option_type=scheme_type,
            )

            extracted["scheme_name"] = _clean_whitespace(scheme_name)
            extracted["expense_ratio"] = normalize_expense_ratio(mf.get("expense_ratio"))
            extracted["exit_load"] = normalize_exit_load(mf.get("exit_load"))
            extracted["min_sip"] = normalize_currency_amount(mf.get("min_sip_investment"))
            extracted["min_lumpsum"] = normalize_currency_amount(mf.get("min_investment_amount"))
            extracted["lock_in_period"] = normalize_lock_in(
                mf.get("lock_in"),
                category=scheme_meta.category,
                scheme_name=scheme_name,
            )
            extracted["riskometer"] = normalize_riskometer(
                meta_desc=mf.get("meta_desc"),
                nfo_risk=mf.get("nfo_risk"),
            )
            benchmark = mf.get("benchmark_name") or mf.get("benchmark")
            extracted["benchmark_index"] = _clean_whitespace(benchmark) if benchmark else None

            desc = mf.get("description")
            extracted["investment_objective"] = _clean_whitespace(desc) if desc else None

            # Phase 7 allowlisted volatile scalars only (never return_stats / ratings).
            extracted["nav"] = normalize_nav(mf.get("nav"))
            extracted["nav_date"] = normalize_as_of_date(mf.get("nav_date"))
            extracted["aum"] = normalize_aum_display(mf.get("aum"))
            aum_as_of = normalize_as_of_date(mf.get("aum_date")) or extracted["nav_date"]
            extracted["aum_as_of"] = aum_as_of
            # Optional holdings metadata date for as_of enrichment only — never index holdings.
            portfolio_date = None
            holdings = mf.get("holdings")
            if isinstance(holdings, dict):
                portfolio_date = normalize_as_of_date(
                    holdings.get("portfolio_date")
                    or holdings.get("as_of")
                    or holdings.get("date")
                )
            if portfolio_date is None:
                portfolio_date = normalize_as_of_date(mf.get("portfolio_date"))
            extracted["portfolio_date"] = portfolio_date

            sub_cat = mf.get("sub_category")
            cat = mf.get("category")
            if sub_cat and cat:
                extracted["category"] = f"{cat} - {sub_cat}"
            else:
                extracted["category"] = scheme_meta.category

            return extracted

    # Fallback: parse visible HTML tables/key-value blocks if __NEXT_DATA__ is absent
    return parse_amc_scheme_html(html_text, scheme_meta)


def parse_amc_scheme_html(
    html_text: str,
    scheme_meta: SchemeSource,
) -> Dict[str, Any]:
    """Parse official AMC HTML tables and sections via BeautifulSoup4."""
    soup = BeautifulSoup(html_text, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()

    extracted: Dict[str, Any] = {}
    kv_pairs: List[tuple[str, str]] = []

    for row in soup.find_all("tr"):
        cells = [_clean_whitespace(c.get_text(" ")) for c in row.find_all(["th", "td"])]
        if len(cells) >= 2 and cells[0] and cells[1]:
            kv_pairs.append((cells[0].lower(), cells[1]))

    for dl in soup.find_all("dl"):
        dts = dl.find_all("dt")
        dds = dl.find_all("dd")
        for dt, dd in zip(dts, dds):
            kv_pairs.append(
                (_clean_whitespace(dt.get_text(" ")).lower(), _clean_whitespace(dd.get_text(" ")))
            )

    for key, val in kv_pairs:
        # Never pick Regular Plan / IDCW rows when Direct Plan is required
        if "regular" in key or "idcw" in key or "dividend" in key:
            continue
        if ("expense ratio" in key or "ter" in key) and "expense_ratio" not in extracted:
            ter = normalize_expense_ratio(val)
            if ter:
                extracted["expense_ratio"] = ter
        elif "exit load" in key and "exit_load" not in extracted:
            extracted["exit_load"] = normalize_exit_load(val)
        elif ("min" in key and "sip" in key) and "min_sip" not in extracted:
            amt = normalize_currency_amount(val)
            if amt:
                extracted["min_sip"] = amt
        elif ("min" in key and ("lumpsum" in key or "investment" in key)) and "min_lumpsum" not in extracted:
            amt = normalize_currency_amount(val)
            if amt:
                extracted["min_lumpsum"] = amt
        elif "lock-in" in key or "lock in" in key:
            extracted["lock_in_period"] = normalize_lock_in(
                val,
                category=scheme_meta.category,
                scheme_name=scheme_meta.scheme_name,
            )
        elif "benchmark" in key and "benchmark_index" not in extracted and len(val) > 3:
            extracted["benchmark_index"] = val
        elif "riskometer" in key or "risk" in key:
            risk = normalize_riskometer(raw_text=f"riskometer: {val}")
            if risk:
                extracted["riskometer"] = risk

    full_text = _clean_whitespace(soup.get_text(" "))
    if "riskometer" not in extracted:
        risk = normalize_riskometer(raw_text=full_text)
        if risk:
            extracted["riskometer"] = risk

    return extracted


def parse_official_pdf_disclosure(
    pdf_path: Path,
    scheme_meta: SchemeSource,
) -> Dict[str, Any]:
    """Parse official AMC SID/KIM/Factsheet PDF tables & text using pdfplumber."""
    extracted: Dict[str, Any] = {}
    text_parts: List[str] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if page_text:
                text_parts.append(page_text)

            for table in page.extract_tables() or []:
                for row in table:
                    cells = [_clean_whitespace(str(c)) for c in row if c is not None and str(c).strip()]
                    if len(cells) < 2:
                        continue
                    key = cells[0].lower()
                    val = " ".join(cells[1:])

                    # Guard against mixing Regular Plan or IDCW rows into Direct Growth extraction
                    if "regular" in key or "idcw" in key or "dividend" in key:
                        continue

                    if ("expense ratio" in key or "ter" in key) and (
                        "direct" in key or "direct" in val.lower() or "expense_ratio" not in extracted
                    ):
                        ter = normalize_expense_ratio(val)
                        if ter:
                            extracted["expense_ratio"] = ter
                    elif "exit load" in key and "exit_load" not in extracted:
                        extracted["exit_load"] = normalize_exit_load(val)
                    elif ("minimum" in key or "min" in key) and "sip" in key and "min_sip" not in extracted:
                        amt = normalize_currency_amount(val)
                        if amt:
                            extracted["min_sip"] = amt
                    elif (
                        ("minimum" in key or "min" in key)
                        and ("lumpsum" in key or "application" in key or "investment" in key)
                        and "min_lumpsum" not in extracted
                    ):
                        amt = normalize_currency_amount(val)
                        if amt:
                            extracted["min_lumpsum"] = amt
                    elif "lock-in" in key or "lock in" in key:
                        extracted["lock_in_period"] = normalize_lock_in(
                            val,
                            category=scheme_meta.category,
                            scheme_name=scheme_meta.scheme_name,
                        )
                    elif "benchmark" in key and "benchmark_index" not in extracted:
                        extracted["benchmark_index"] = val
                    elif "riskometer" in key:
                        risk = normalize_riskometer(raw_text=f"riskometer: {val}")
                        if risk:
                            extracted["riskometer"] = risk

    combined_text = _clean_whitespace("\n".join(text_parts))
    if "expense_ratio" not in extracted:
        m = re.search(
            r"Direct\s+Plan[^\n]{0,40}?(?:TER|Expense\s+Ratio)\s*[:\-]?\s*(\d+(?:\.\d+)?\s*%)",
            combined_text,
            flags=re.IGNORECASE,
        )
        if m:
            ter = normalize_expense_ratio(m.group(1))
            if ter:
                extracted["expense_ratio"] = ter

    if "riskometer" not in extracted:
        risk = normalize_riskometer(raw_text=combined_text)
        if risk:
            extracted["riskometer"] = risk

    return extracted


def _load_snapshot_metadata(raw_dir: Path) -> Dict[str, Any]:
    meta_path = raw_dir / "snapshot_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing {meta_path}. Run `python scripts/ingest_sources.py` first."
        )
    return json.loads(meta_path.read_text(encoding="utf-8"))


def extract_and_normalize_schemes(
    manifest: SourcesManifest,
    raw_dir: Path,
) -> List[SchemeFactRecord]:
    """Extract, cross-check, and normalize all 10 Direct Growth schemes from data/raw/."""
    meta_index = _load_snapshot_metadata(raw_dir)
    snapshots = meta_index.get("snapshots", [])
    run_date = meta_index.get("run_date") or manifest.last_reviewed

    records: List[SchemeFactRecord] = []

    for scheme in manifest.schemes:
        scheme_snaps = [
            s for s in snapshots if s.get("ok") and scheme.scheme_slug in s.get("linked_schemes", [])
        ]

        groww_data: Dict[str, Any] = {}
        amc_html_data: Dict[str, Any] = {}
        amc_pdf_data: Dict[str, Any] = {}
        cross_check_notes: List[str] = []

        selected_source_url = str(scheme.reference_groww_url)
        selected_last_updated = run_date

        for snap in scheme_snaps:
            raw_file = snap.get("raw_file")
            if not raw_file:
                continue
            file_path = raw_dir / raw_file
            if not file_path.exists():
                continue

            roles = set(snap.get("roles", []))
            snap_date = snap.get("fetched_at") or run_date

            if file_path.suffix.lower() == ".pdf":
                parsed = parse_official_pdf_disclosure(file_path, scheme)
                amc_pdf_data.update({k: v for k, v in parsed.items() if v is not None})
                selected_last_updated = snap_date
            elif "reference_groww" in roles:
                html_text = file_path.read_text(encoding="utf-8", errors="ignore")
                parsed = parse_groww_scheme_html(html_text, scheme)
                groww_data.update({k: v for k, v in parsed.items() if v is not None})
                selected_source_url = snap.get("source_url") or str(scheme.reference_groww_url)
                selected_last_updated = snap_date
            elif "official_scheme" in roles:
                html_text = file_path.read_text(encoding="utf-8", errors="ignore")
                parsed = parse_amc_scheme_html(html_text, scheme)
                amc_html_data.update({k: v for k, v in parsed.items() if v is not None})

        # Merge priority: official PDF disclosures > Groww structured Direct-Growth data > AMC HTML
        def _pick(field_name: str, default: Optional[str] = None) -> Optional[str]:
            val = amc_pdf_data.get(field_name) or groww_data.get(field_name) or amc_html_data.get(field_name)
            if (
                amc_pdf_data.get(field_name)
                and groww_data.get(field_name)
                and amc_pdf_data[field_name] != groww_data[field_name]
            ):
                cross_check_notes.append(
                    f"Cross-check '{field_name}': preferred official PDF ({amc_pdf_data[field_name]}) "
                    f"over reference page ({groww_data[field_name]})."
                )
            return val or default

        benchmark = _pick("benchmark_index")
        if not benchmark and scheme.scheme_slug in OFFICIAL_STATUTORY_BENCHMARK_OVERRIDES:
            benchmark = OFFICIAL_STATUTORY_BENCHMARK_OVERRIDES[scheme.scheme_slug]
            cross_check_notes.append(
                "Used official AMC statutory Tier-1 benchmark because reference snapshot omitted benchmark_name."
            )

        lock_in = _pick(
            "lock_in_period",
            default=normalize_lock_in(None, category=scheme.category, scheme_name=scheme.scheme_name),
        )

        nav = groww_data.get("nav")
        nav_date = groww_data.get("nav_date")
        aum = groww_data.get("aum")
        aum_as_of = groww_data.get("aum_as_of") or nav_date
        portfolio_date = groww_data.get("portfolio_date")

        record = SchemeFactRecord(
            scheme_slug=scheme.scheme_slug,
            scheme_name=scheme.scheme_name,
            amc=scheme.amc,
            plan_type=scheme.plan_type,
            category=_pick("category", default=scheme.category) or scheme.category,
            expense_ratio=_pick("expense_ratio") or "Not available in snapshot",
            exit_load=_pick("exit_load", default="Nil") or "Nil",
            min_sip=_pick("min_sip") or "Not available in snapshot",
            min_lumpsum=_pick("min_lumpsum") or "Not available in snapshot",
            lock_in_period=lock_in or "Nil (No lock-in period)",
            riskometer=_pick("riskometer") or "Not available in snapshot",
            benchmark_index=benchmark or "Not available in snapshot",
            investment_objective=_pick("investment_objective") or "Not available in snapshot",
            source_url=selected_source_url,
            factsheet_url=str(scheme.factsheet_url),
            reference_groww_url=str(scheme.reference_groww_url),
            last_updated=selected_last_updated,
            nav=nav,
            nav_date=nav_date,
            aum=aum,
            aum_as_of=aum_as_of,
            portfolio_date=portfolio_date,
            cross_check_notes=cross_check_notes,
        )
        records.append(record)

    return records


def save_normalized_schemes(records: List[SchemeFactRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "total_schemes": len(records),
        "schemes": [r.model_dump() for r in records],
    }
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description=(
            "Extract/normalize scheme facts and optionally build the hybrid "
            "ChromaDB + BM25 index (Phase 1 Task 4)."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=settings.sources_manifest_path,
        help="Path to sources_manifest.json",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Path to raw snapshots directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "normalized_schemes.json",
        help="Output path for normalized_schemes.json",
    )
    parser.add_argument(
        "--build-index",
        action="store_true",
        help=(
            "After normalization, build chunks.jsonl and upsert BAAI/bge-small-en-v1.5 "
            "embeddings into ChromaDB + BM25 artifacts."
        ),
    )
    parser.add_argument(
        "--chunks-only",
        action="store_true",
        help="Build chunks.jsonl from existing normalized_schemes.json without re-extracting.",
    )
    parser.add_argument(
        "--chunks-output",
        type=Path,
        default=settings.processed_chunks_path,
        help="Output path for chunks.jsonl",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Skip extraction and reuse existing normalized_schemes.json (for re-indexing).",
    )
    parser.add_argument(
        "--from-chunks",
        action="store_true",
        help=(
            "Build Chroma + BM25 only from an existing chunks.jsonl "
            "(no raw snapshots required — use for Docker/Railway deploys)."
        ),
    )
    return parser.parse_args(argv)


def build_hybrid_index(
    *,
    manifest_path: Path,
    normalized_path: Path,
    raw_dir: Path,
    chunks_output: Path,
) -> Dict[str, Any]:
    """Build chunks + BM25 + Chroma index using local BAAI/bge-small-en-v1.5 embeddings."""
    from scripts.build_chunks import build_all_chunks, write_chunks_jsonl
    from backend.app.rag.indexing import build_indexes_from_chunks

    manifest = load_sources_manifest(manifest_path)
    chunks, discarded = build_all_chunks(
        manifest=manifest,
        normalized_path=normalized_path,
        raw_dir=raw_dir,
    )
    write_chunks_jsonl(chunks, chunks_output)
    index_stats = build_indexes_from_chunks(chunks, reset_chroma=True)
    index_stats["discarded_chunks"] = discarded
    index_stats["chunks_path"] = str(chunks_output)
    return index_stats


def build_index_from_existing_chunks(chunks_path: Path) -> Dict[str, Any]:
    """Upsert committed ``chunks.jsonl`` into Chroma + BM25 without re-chunking."""
    from backend.app.rag.indexing import build_indexes_from_chunks, load_chunks_jsonl

    if not chunks_path.is_file():
        raise FileNotFoundError(f"chunks.jsonl missing: {chunks_path}")
    chunks = load_chunks_jsonl(chunks_path)
    if not chunks:
        raise ValueError(f"chunks.jsonl is empty: {chunks_path}")
    index_stats = build_indexes_from_chunks(chunks, reset_chroma=True)
    index_stats["chunks_path"] = str(chunks_path)
    index_stats["source"] = "from_chunks"
    return index_stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)

    if args.from_chunks:
        try:
            stats = build_index_from_existing_chunks(args.chunks_output)
        except (FileNotFoundError, ValueError) as exc:
            logger.error("%s", exc)
            return 1
        logger.info("Hybrid index build complete: %s", stats)
        return 0

    manifest = load_sources_manifest(args.manifest)

    if not args.chunks_only and not args.skip_extract:
        records = extract_and_normalize_schemes(manifest, args.raw_dir)
        save_normalized_schemes(records, args.output)
        logger.info("Extracted and normalized %d schemes -> %s", len(records), args.output)
        for rec in records:
            logger.info(
                "  - %s | TER=%s | SIP=%s | NAV=%s (%s) | AUM=%s | Lock-in=%s | Risk=%s",
                rec.scheme_name,
                rec.expense_ratio,
                rec.min_sip,
                rec.nav or "n/a",
                rec.nav_date or "n/a",
                rec.aum or "n/a",
                rec.lock_in_period,
                rec.riskometer,
            )
    elif not args.output.exists():
        logger.error("Normalized schemes file missing: %s", args.output)
        return 1

    if args.build_index or args.chunks_only:
        stats = build_hybrid_index(
            manifest_path=args.manifest,
            normalized_path=args.output,
            raw_dir=args.raw_dir,
            chunks_output=args.chunks_output,
        )
        logger.info("Hybrid index build complete: %s", stats)
        if args.chunks_only and not args.build_index:
            # chunks_only still builds BM25/Chroma because Task 4 indexes from chunks.
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
