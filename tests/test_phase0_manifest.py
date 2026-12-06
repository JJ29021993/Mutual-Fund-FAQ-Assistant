"""Phase 0 verification tests: configuration constants and canonical source manifest."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.app.config import (
    ALLOWED_DOMAINS,
    DISCLAIMER_TEXT,
    MAX_RESPONSE_SENTENCES,
    PROJECT_ROOT,
    STARTER_QUESTIONS,
    is_url_allowed,
)
from backend.app.manifest_schema import (
    ReferenceDocumentSource,
    SchemeSource,
    load_sources_manifest,
)

EXPECTED_GROWW_URLS = {
    "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
    "https://groww.in/mutual-funds/hdfc-small-cap-fund-direct-growth",
    "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth",
    "https://groww.in/mutual-funds/hdfc-silver-etf-fof-direct-growth",
    "https://groww.in/mutual-funds/hdfc-multi-cap-fund-direct-growth",
    "https://groww.in/mutual-funds/quantum-ethical-fund-direct-growth",
    "https://groww.in/mutual-funds/quantum-small-cap-fund-direct-growth",
    "https://groww.in/mutual-funds/quantum-flexi-cap-fund-direct-growth",
    "https://groww.in/mutual-funds/quantum-elss-tax-saver-fund-direct-growth",
    "https://groww.in/mutual-funds/quantum-multi-asset-allocation-fund-direct-growth",
}


def test_compliance_constants() -> None:
    assert DISCLAIMER_TEXT == "Facts-only. No investment advice."
    assert MAX_RESPONSE_SENTENCES == 3
    assert len(STARTER_QUESTIONS) == 3
    assert "hdfcfund.com" in ALLOWED_DOMAINS
    assert "quantumamc.com" in ALLOWED_DOMAINS
    assert "amfiindia.com" in ALLOWED_DOMAINS
    assert "sebi.gov.in" in ALLOWED_DOMAINS
    assert "groww.in" in ALLOWED_DOMAINS


def test_url_allowlist_blocks_third_party_blogs_and_aggregators() -> None:
    assert is_url_allowed("https://www.hdfcfund.com/investor-services/factsheets")
    assert is_url_allowed("https://www.quantumamc.com/factsheets")
    assert is_url_allowed("https://www.amfiindia.com/investor-corner")
    assert is_url_allowed("https://investor.sebi.gov.in/")
    assert is_url_allowed("https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth")

    # Non-HTTPS or unauthorized third-party sources must be rejected
    assert not is_url_allowed("http://www.hdfcfund.com/investor-services/factsheets")
    assert not is_url_allowed("https://www.valueresearchonline.com/funds/1234")
    assert not is_url_allowed("https://www.moneycontrol.com/mutual-funds/nav/hdfc")
    assert not is_url_allowed("https://medium.com/finance/best-mutual-funds")
    assert not is_url_allowed("https://evil-hdfcfund.com/phishing")


def test_sources_manifest_validates_and_covers_all_ten_schemes() -> None:
    manifest_path = PROJECT_ROOT / "data" / "manifest" / "sources_manifest.json"
    manifest = load_sources_manifest(manifest_path)

    assert len(manifest.schemes) == 10

    hdfc_schemes = [s for s in manifest.schemes if s.amc == "HDFC Mutual Fund"]
    quantum_schemes = [s for s in manifest.schemes if s.amc == "Quantum Mutual Fund"]
    assert len(hdfc_schemes) == 5
    assert len(quantum_schemes) == 5

    groww_urls = {str(s.reference_groww_url) for s in manifest.schemes}
    assert groww_urls == EXPECTED_GROWW_URLS

    for scheme in manifest.schemes:
        assert is_url_allowed(str(scheme.reference_groww_url))
        assert is_url_allowed(str(scheme.official_scheme_url))
        assert is_url_allowed(str(scheme.sid_kim_url))
        assert is_url_allowed(str(scheme.factsheet_url))

    for doc in manifest.procedural_and_regulatory_sources:
        assert is_url_allowed(str(doc.source_url))


def test_schema_rejects_unallowlisted_urls() -> None:
    with pytest.raises(ValidationError):
        SchemeSource(
            scheme_slug="fake-scheme",
            scheme_name="Fake Mutual Fund Direct Growth",
            amc="HDFC Mutual Fund",
            category="Mid Cap",
            aliases=["fake", "fake fund"],
            reference_groww_url="https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
            official_scheme_url="https://www.moneycontrol.com/fake-fund",
            sid_kim_url="https://www.hdfcfund.com/statutory-disclosure/scheme-information-document",
            factsheet_url="https://www.hdfcfund.com/investor-services/factsheets",
        )

    with pytest.raises(ValidationError):
        ReferenceDocumentSource(
            source_id="third_party_blog",
            title="Random Finance Blog Post",
            doc_type="regulatory",
            authority="AMFI",
            topics=["investor_education"],
            source_url="https://randomfinanceblog.example.com/elss",
            description="Unauthorized blog link that must be rejected.",
        )
