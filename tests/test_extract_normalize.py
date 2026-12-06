"""Unit & integration tests for Phase 1 Task 2: Structured Extraction & Normalization."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.app.config import PROJECT_ROOT
from backend.app.manifest_schema import load_sources_manifest
from scripts.build_index import (
    PlanMismatchError,
    assert_direct_growth_plan,
    extract_and_normalize_schemes,
    normalize_currency_amount,
    normalize_exit_load,
    normalize_expense_ratio,
    normalize_lock_in,
    normalize_riskometer,
    parse_amc_scheme_html,
    parse_groww_scheme_html,
)


def test_direct_growth_guard_blocks_regular_and_idcw() -> None:
    assert_direct_growth_plan(
        scheme_name="HDFC Mid Cap Fund Direct Growth",
        plan_type="Direct",
        option_type="Growth",
    )

    with pytest.raises(PlanMismatchError):
        assert_direct_growth_plan(
            scheme_name="HDFC Mid Cap Fund Regular Growth",
            plan_type="Regular",
            option_type="Growth",
        )

    with pytest.raises(PlanMismatchError):
        assert_direct_growth_plan(
            scheme_name="HDFC Mid Cap Fund Direct IDCW",
            plan_type="Direct",
            option_type="IDCW",
        )


def test_normalizers_format_financial_fields_cleanly() -> None:
    assert normalize_expense_ratio("0.73") == "0.73%"
    assert normalize_expense_ratio("0.97%") == "0.97%"
    assert normalize_currency_amount(100) == "₹100"
    assert normalize_currency_amount("500") == "₹500"
    assert normalize_exit_load("Nil") == "Nil"
    assert normalize_exit_load("Exit load of 1% if redeemed within 1 year") == (
        "Exit load of 1% if redeemed within 1 year."
    )
    assert normalize_lock_in(
        {"years": 3, "months": 0, "days": 0},
        category="ELSS (Tax Saving)",
        scheme_name="Quantum ELSS Tax Saver Fund Direct Growth",
    ) == "3 years (statutory ELSS lock-in)"
    assert normalize_lock_in(
        {"years": None, "months": None, "days": None},
        category="Mid Cap",
        scheme_name="HDFC Mid Cap Fund Direct Growth",
    ) == "Nil (No lock-in period)"


def test_riskometer_prefers_current_disclosure_over_legacy_nfo_risk() -> None:
    risk = normalize_riskometer(
        meta_desc="HDFC Mid Cap Fund Direct Growth ... Risk is Very High",
        nfo_risk="Moderately High",
    )
    assert risk == "Very High"


def test_parse_groww_html_rejects_regular_plan_and_ignores_returns() -> None:
    manifest = load_sources_manifest(PROJECT_ROOT / "data" / "manifest" / "sources_manifest.json")
    scheme = manifest.schemes[0]

    regular_html = (
        '<html><script id="__NEXT_DATA__" type="application/json">'
        '{"props":{"pageProps":{"mfServerSideData":{'
        '"scheme_name":"HDFC Mid Cap Fund Regular Growth",'
        '"plan_type":"Regular","scheme_type":"Growth","expense_ratio":"1.45"'
        '}}}}</script></html>'
    )
    with pytest.raises(PlanMismatchError):
        parse_groww_scheme_html(regular_html, scheme)

    direct_html = (
        '<html><script id="__NEXT_DATA__" type="application/json">'
        '{"props":{"pageProps":{"mfServerSideData":{'
        '"scheme_name":"HDFC Mid Cap Fund Direct Growth",'
        '"plan_type":"Direct","scheme_type":"Growth","expense_ratio":"0.73",'
        '"exit_load":"Exit load of 1% if redeemed within 1 year",'
        '"min_sip_investment":100,"min_investment_amount":100,'
        '"lock_in":{"years":null,"months":null,"days":null},'
        '"meta_desc":"HDFC Mid Cap Fund Direct Growth. Risk is Very High",'
        '"nfo_risk":"Moderately High",'
        '"benchmark_name":"NIFTY Midcap 150 Total Return Index",'
        '"description":"Invests predominantly in mid-cap companies.",'
        '"stats":[{"type":"FUND_RETURN","stat_3y":19.5}]'
        '}}}}</script></html>'
    )
    parsed = parse_groww_scheme_html(direct_html, scheme)
    assert parsed["expense_ratio"] == "0.73%"
    assert parsed["riskometer"] == "Very High"
    assert "stats" not in parsed
    assert "return_stats" not in parsed


def test_parse_amc_html_table_skips_regular_plan_rows() -> None:
    manifest = load_sources_manifest(PROJECT_ROOT / "data" / "manifest" / "sources_manifest.json")
    scheme = manifest.schemes[0]

    html = """
    <html><body>
      <table>
        <tr><th>Regular Plan Expense Ratio</th><td>1.55%</td></tr>
        <tr><th>Direct Plan Expense Ratio</th><td>0.73%</td></tr>
        <tr><th>Exit Load</th><td>1% if redeemed within 1 year</td></tr>
        <tr><th>Minimum SIP</th><td>Rs. 100</td></tr>
        <tr><th>Benchmark</th><td>NIFTY Midcap 150 TRI</td></tr>
        <tr><th>Riskometer</th><td>Very High</td></tr>
      </table>
    </body></html>
    """
    parsed = parse_amc_scheme_html(html, scheme)
    assert parsed["expense_ratio"] == "0.73%"
    assert parsed["min_sip"] == "₹100"
    assert parsed["benchmark_index"] == "NIFTY Midcap 150 TRI"
    assert parsed["riskometer"] == "Very High"


def test_extract_and_normalize_all_ten_downloaded_schemes() -> None:
    raw_dir = PROJECT_ROOT / "data" / "raw"
    if not (raw_dir / "snapshot_metadata.json").exists():
        pytest.skip("Raw snapshots not present; run scripts/ingest_sources.py first.")

    manifest = load_sources_manifest(PROJECT_ROOT / "data" / "manifest" / "sources_manifest.json")
    records = extract_and_normalize_schemes(manifest, raw_dir)

    assert len(records) == 10
    by_slug = {r.scheme_slug: r for r in records}

    # Every scheme must have verified non-placeholder core facts
    for rec in records:
        assert rec.plan_type == "Direct - Growth"
        assert rec.expense_ratio.endswith("%"), f"Missing TER for {rec.scheme_slug}"
        assert rec.min_sip.startswith("₹"), f"Missing min SIP for {rec.scheme_slug}"
        assert rec.min_lumpsum.startswith("₹"), f"Missing min lumpsum for {rec.scheme_slug}"
        assert rec.riskometer in {
            "Low",
            "Low to Moderate",
            "Moderate",
            "Moderately High",
            "High",
            "Very High",
        }
        assert rec.benchmark_index != "Not available in snapshot"
        assert rec.investment_objective != "Not available in snapshot"

    # Explicit ELSS vs non-ELSS lock-in verification
    assert "3 years" in by_slug["quantum-elss-tax-saver-fund-direct-growth"].lock_in_period
    assert "Nil" in by_slug["hdfc-mid-cap-fund-direct-growth"].lock_in_period
