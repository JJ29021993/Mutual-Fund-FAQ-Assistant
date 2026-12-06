"""Deploy-oriented index rebuild from committed chunks.jsonl (no data/raw)."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.build_index import build_index_from_existing_chunks, parse_args


def test_parse_args_from_chunks_flag() -> None:
    args = parse_args(["--from-chunks"])
    assert args.from_chunks is True


def test_build_index_from_existing_chunks_missing(tmp_path: Path) -> None:
    missing = tmp_path / "chunks.jsonl"
    with pytest.raises(FileNotFoundError):
        build_index_from_existing_chunks(missing)


def test_build_index_from_existing_chunks_empty(tmp_path: Path) -> None:
    empty = tmp_path / "chunks.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        build_index_from_existing_chunks(empty)
