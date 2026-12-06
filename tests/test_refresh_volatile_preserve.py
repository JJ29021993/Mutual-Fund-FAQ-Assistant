"""Schemes-only refresh must keep committed procedural/regulatory chunks."""

from __future__ import annotations

import json
from pathlib import Path

from backend.app.rag.chunk_models import CorpusChunk
from scripts.refresh_volatile import (
    ensure_ok_snapshot_urls,
    load_preservable_chunks,
    merge_preserved_chunks,
)


def _chunk(
    *,
    chunk_id: str,
    doc_type: str,
    fact_category: str,
    text: str,
    source_url: str,
    source_authority: str = "mfcentral",
) -> CorpusChunk:
    return CorpusChunk(
        chunk_id=chunk_id,
        doc_type=doc_type,  # type: ignore[arg-type]
        amc="HDFC Mutual Fund",
        scheme_slug="*",
        scheme_name="",
        plan_type="Direct Growth",
        category="procedural",
        fact_category=fact_category,
        text=text,
        embed_text=text,
        source_url=source_url,
        source_authority=source_authority,  # type: ignore[arg-type]
        provenance="test",
        factsheet_url="",
        reference_groww_url="",
        last_updated="2026-11-29",
        as_of=None,
        volatile=False,
        needs_review=False,
        content_sha256="abc",
    )


def test_load_preservable_chunks_filters_doc_types(tmp_path: Path) -> None:
    path = tmp_path / "chunks.jsonl"
    rows = [
        _chunk(
            chunk_id="a",
            doc_type="procedural",
            fact_category="cas_statement",
            text="How to download CAS.",
            source_url="https://www.mfcentral.com/",
        ),
        _chunk(
            chunk_id="b",
            doc_type="scheme_fact",
            fact_category="nav",
            text="NAV is 10.",
            source_url="https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
            source_authority="groww",
        ),
    ]
    path.write_text(
        "\n".join(c.model_dump_json() for c in rows) + "\n",
        encoding="utf-8",
    )
    preserved = load_preservable_chunks(path)
    assert [c.chunk_id for c in preserved] == ["a"]


def test_merge_preserved_chunks_adds_missing_topics() -> None:
    rebuilt = [
        _chunk(
            chunk_id="nav1",
            doc_type="scheme_fact",
            fact_category="nav",
            text="NAV card",
            source_url="https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
            source_authority="groww",
        )
    ]
    preserved = [
        _chunk(
            chunk_id="proc-cas",
            doc_type="procedural",
            fact_category="cas_statement",
            text="CAS download steps",
            source_url="https://www.mfcentral.com/",
        ),
        _chunk(
            chunk_id="reg-risk",
            doc_type="regulatory",
            fact_category="riskometer",
            text="SEBI riskometer explanation",
            source_url="https://investor.sebi.gov.in/",
            source_authority="sebi",
        ),
    ]
    merged = merge_preserved_chunks(rebuilt, preserved)
    ids = {c.chunk_id for c in merged}
    assert ids == {"nav1", "proc-cas", "reg-risk"}


def test_merge_preserved_chunks_skips_duplicate_text() -> None:
    rebuilt = [
        _chunk(
            chunk_id="new-id",
            doc_type="procedural",
            fact_category="how_to_invest",
            text="Same FAQ body",
            source_url="https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
            source_authority="groww",
        )
    ]
    preserved = [
        _chunk(
            chunk_id="old-id",
            doc_type="procedural",
            fact_category="how_to_invest",
            text="Same FAQ body",
            source_url="https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
            source_authority="groww",
        )
    ]
    merged = merge_preserved_chunks(rebuilt, preserved)
    assert [c.chunk_id for c in merged] == ["new-id"]


def test_ensure_ok_snapshot_urls_adds_missing(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "snapshot_metadata.json").write_text(
        json.dumps(
            {
                "snapshots": [
                    {
                        "snapshot_id": "groww-1",
                        "source_url": "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
                        "ok": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    added = ensure_ok_snapshot_urls(
        raw_dir,
        {
            "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
            "https://www.mfcentral.com/",
            "https://investor.sebi.gov.in/",
        },
    )
    assert added == 2
    meta = json.loads((raw_dir / "snapshot_metadata.json").read_text(encoding="utf-8"))
    ok_urls = {s["source_url"] for s in meta["snapshots"] if s.get("ok")}
    assert "https://www.mfcentral.com/" in ok_urls
    assert "https://investor.sebi.gov.in/" in ok_urls
