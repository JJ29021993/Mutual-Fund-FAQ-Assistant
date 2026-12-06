"""Unit tests for Phase 1 Task 1: Source Acquisition & Snapshotter."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import httpx
import pytest

from backend.app.config import PROJECT_ROOT
from backend.app.manifest_schema import load_sources_manifest
from scripts.ingest_sources import (
    DisallowedRedirectError,
    build_fetch_targets,
    fetch_with_allowlisted_redirects,
    run_ingestion,
)


def test_build_fetch_targets_deduplicates_shared_amc_urls() -> None:
    manifest = load_sources_manifest(PROJECT_ROOT / "data" / "manifest" / "sources_manifest.json")
    targets = build_fetch_targets(manifest)

    urls = [t.url for t in targets]
    assert len(urls) == len(set(urls)), "Duplicate URLs should be deduplicated"

    # Shared HDFC factsheet URL should link all 5 HDFC schemes
    hdfc_factsheet = next(
        t for t in targets if t.url == "https://www.hdfcfund.com/investor-services/factsheets"
    )
    assert len(hdfc_factsheet.linked_schemes) == 5
    assert "factsheet" in hdfc_factsheet.roles

    # Shared Quantum factsheet URL should link all 5 Quantum schemes
    quantum_factsheet = next(
        t for t in targets if t.url == "https://www.quantumamc.com/factsheets"
    )
    assert len(quantum_factsheet.linked_schemes) == 5


@pytest.mark.asyncio
async def test_redirect_to_disallowed_domain_is_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "www.hdfcfund.com":
            return httpx.Response(
                302,
                headers={"Location": "https://untrusted-blog.example.com/mutual-funds"},
            )
        return httpx.Response(200, text="should never reach here")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
        with pytest.raises(DisallowedRedirectError):
            await fetch_with_allowlisted_redirects(
                client,
                "https://www.hdfcfund.com/investor-services/factsheets",
                backoff_base=0.0,
            )


@pytest.mark.asyncio
async def test_redirect_within_allowlisted_domains_succeeds() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://www.hdfcfund.com/old-path":
            return httpx.Response(
                301,
                headers={"Location": "https://www.hdfcfund.com/investor-services/factsheets"},
            )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            text="<html><body>HDFC Official Factsheets</body></html>",
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
        resp, canonical_url, chain = await fetch_with_allowlisted_redirects(
            client,
            "https://www.hdfcfund.com/old-path",
            backoff_base=0.0,
        )
        assert resp.status_code == 200
        assert canonical_url == "https://www.hdfcfund.com/investor-services/factsheets"
        assert chain == [
            "https://www.hdfcfund.com/old-path",
            "https://www.hdfcfund.com/investor-services/factsheets",
        ]


@pytest.mark.asyncio
async def test_retry_on_503_then_succeed() -> None:
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(503, text="Service Temporarily Unavailable")
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text="<html><body>Recovered</body></html>",
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, follow_redirects=False) as client:
        resp, _, _ = await fetch_with_allowlisted_redirects(
            client,
            "https://www.quantumamc.com/factsheets",
            max_retries=3,
            backoff_base=0.0,
        )
        assert resp.status_code == 200
        assert attempts["count"] == 2


@pytest.mark.asyncio
async def test_run_ingestion_writes_raw_files_sha256_and_iso_metadata(tmp_path: Path) -> None:
    html_payload = b"<html><body><h1>HDFC Mid Cap Fund Direct Growth</h1></body></html>"
    pdf_payload = b"%PDF-1.4 mock official factsheet bytes"

    def handler(request: httpx.Request) -> httpx.Response:
        if "factsheets" in request.url.path:
            return httpx.Response(
                200,
                headers={"Content-Type": "application/pdf"},
                content=pdf_payload,
            )
        if "quantum-ethical" in request.url.path:
            return httpx.Response(
                302,
                headers={"Location": "https://moneycontrol.com/blocked"},
            )
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            content=html_payload,
        )

    transport = httpx.MockTransport(handler)
    manifest_path = PROJECT_ROOT / "data" / "manifest" / "sources_manifest.json"
    summary = await run_ingestion(
        manifest_path=manifest_path,
        raw_dir=tmp_path,
        limit=6,
        transport=transport,
        backoff_base=0.0,
    )

    assert summary["total_targets"] == 6
    assert re.match(r"^\d{4}-\d{2}-\d{2}$", summary["run_date"])

    meta_index = json.loads((tmp_path / "snapshot_metadata.json").read_text(encoding="utf-8"))
    assert len(meta_index["snapshots"]) == 6

    for snap in meta_index["snapshots"]:
        assert re.match(r"^\d{4}-\d{2}-\d{2}$", snap["fetched_at"])
        sidecar = tmp_path / f"{snap['snapshot_id']}.meta.json"
        assert sidecar.exists()

        if snap["ok"]:
            raw_file = tmp_path / snap["raw_file"]
            assert raw_file.exists()
            raw_bytes = raw_file.read_bytes()
            assert snap["sha256"] == hashlib.sha256(raw_bytes).hexdigest()
            assert snap["byte_length"] == len(raw_bytes)
        else:
            assert "blocked_redirect" in (snap["error"] or "")
            assert snap["raw_file"] is None
