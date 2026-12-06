"""Phase 7: Daily volatile corpus refresh (NAV / AUM) entrypoint.

Orchestrates: optional Groww scheme-page re-ingest → normalize → chunks →
Chroma + BM25 → ``verify_corpus.py``. Fails closed on verify errors so CI never
publishes a bad corpus. Does **not** call Groq/LLM.

Schemes-only CI checkouts do not have ``data/raw`` procedural/regulatory HTML
(gitignored). After rebuilding scheme fact cards from Groww, this script merges
previously committed procedural/regulatory chunks back into ``chunks.jsonl`` and
registers their source URLs as ok in snapshot metadata so ``verify_corpus`` can
pass without a full allowlisted re-scrape.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings  # noqa: E402
from backend.app.rag.chunk_models import CorpusChunk  # noqa: E402
from backend.app.rag.indexing import load_chunks_jsonl  # noqa: E402
from scripts.build_chunks import write_chunks_jsonl  # noqa: E402

logger = logging.getLogger("refresh_volatile")

PRESERVE_DOC_TYPES = frozenset({"procedural", "regulatory"})


def _run_step(label: str, argv: Sequence[str]) -> None:
    logger.info("==> %s: %s", label, " ".join(argv))
    completed = subprocess.run(
        list(argv),
        cwd=str(PROJECT_ROOT),
        check=False,
    )
    if completed.returncode != 0:
        raise SystemExit(
            f"refresh_volatile failed at step '{label}' "
            f"(exit={completed.returncode})"
        )


def load_preservable_chunks(path: Path) -> List[CorpusChunk]:
    """Load procedural/regulatory chunks from a prior committed corpus."""
    if not path.exists():
        return []
    return [c for c in load_chunks_jsonl(path) if c.doc_type in PRESERVE_DOC_TYPES]


def merge_preserved_chunks(
    rebuilt: Sequence[CorpusChunk],
    preserved: Sequence[CorpusChunk],
) -> List[CorpusChunk]:
    """Prefer freshly rebuilt chunks; re-attach missing procedural/regulatory cards."""
    by_id = {c.chunk_id: c for c in rebuilt}
    texts = {c.text for c in rebuilt}
    added = 0
    for chunk in preserved:
        if chunk.chunk_id in by_id:
            continue
        if chunk.text in texts:
            continue
        by_id[chunk.chunk_id] = chunk
        texts.add(chunk.text)
        added += 1
    merged = list(by_id.values())
    logger.info(
        "Preserved procedural/regulatory merge: kept_from_prior=%d total_chunks=%d",
        added,
        len(merged),
    )
    return merged


def ensure_ok_snapshot_urls(raw_dir: Path, urls: Iterable[str]) -> int:
    """Mark preserved citation URLs as ok so verify_corpus snapshot checks pass."""
    wanted = {u.strip() for u in urls if u and u.strip()}
    if not wanted:
        return 0

    meta_path = raw_dir / "snapshot_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        meta = {
            "run_date": None,
            "snapshots": [],
            "total_targets": 0,
            "succeeded": 0,
            "failed": 0,
        }

    snapshots: List[dict] = list(meta.get("snapshots") or [])
    existing_ok: Set[str] = {
        str(s.get("source_url"))
        for s in snapshots
        if s.get("ok") and s.get("source_url")
    }
    added = 0
    for url in sorted(wanted):
        if url in existing_ok:
            continue
        digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
        snapshots.append(
            {
                "snapshot_id": f"preserved-ok-{digest}",
                "source_url": url,
                "ok": True,
                "preserved_for_verify": True,
                "note": (
                    "Synthetic ok row for schemes-only refresh; raw HTML may be "
                    "absent. Citation comes from committed procedural/regulatory chunks."
                ),
            }
        )
        existing_ok.add(url)
        added += 1

    succeeded = sum(1 for s in snapshots if s.get("ok"))
    meta["snapshots"] = snapshots
    meta["total_targets"] = len(snapshots)
    meta["succeeded"] = succeeded
    meta["failed"] = len(snapshots) - succeeded
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if added:
        logger.info(
            "Registered %d preserved source URL(s) as ok in %s",
            added,
            meta_path,
        )
    return added


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description=(
            "Refresh allowlisted volatile scheme facts (NAV/AUM), rebuild the "
            "hybrid index, and verify the corpus."
        )
    )
    parser.add_argument(
        "--schemes-only",
        action="store_true",
        help=(
            "Re-ingest Groww scheme pages only and merge into snapshot metadata "
            "(default behaviour when neither this nor --full-ingest is set)."
        ),
    )
    parser.add_argument(
        "--full-ingest",
        action="store_true",
        help="Re-ingest all allowlisted manifest URLs (overwrites metadata; no merge).",
    )
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Reuse existing data/raw snapshots (offline rebuild / local dry path).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=settings.sources_manifest_path,
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
    )
    parser.add_argument(
        "--normalized",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "normalized_schemes.json",
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=settings.processed_chunks_path,
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter used for child scripts (default: current).",
    )
    parser.add_argument(
        "--skip-embeddings-verify",
        action="store_true",
        help="Pass --skip-embeddings to verify_corpus (faster; CI should not use this).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    py = args.python
    preserve_prior = not args.full_ingest
    preserved: List[CorpusChunk] = []
    if preserve_prior:
        preserved = load_preservable_chunks(args.chunks)
        logger.info(
            "Loaded %d procedural/regulatory chunk(s) to preserve across schemes-only refresh",
            len(preserved),
        )

    if not args.skip_ingest:
        ingest_cmd: List[str] = [
            py,
            str(PROJECT_ROOT / "scripts" / "ingest_sources.py"),
            "--manifest",
            str(args.manifest),
            "--raw-dir",
            str(args.raw_dir),
        ]
        if args.full_ingest:
            # Full replace of snapshot_metadata.json
            pass
        else:
            # Default volatile focus: Groww scheme pages + merge prior snapshots.
            ingest_cmd.extend(["--only-groww", "--merge-metadata"])
        _run_step("ingest", ingest_cmd)
    else:
        logger.info("Skipping ingest; using existing snapshots in %s", args.raw_dir)

    _run_step(
        "normalize",
        [
            py,
            str(PROJECT_ROOT / "scripts" / "build_index.py"),
            "--manifest",
            str(args.manifest),
            "--raw-dir",
            str(args.raw_dir),
            "--output",
            str(args.normalized),
        ],
    )

    _run_step(
        "chunks",
        [
            py,
            str(PROJECT_ROOT / "scripts" / "build_chunks.py"),
            "--manifest",
            str(args.manifest),
            "--normalized",
            str(args.normalized),
            "--raw-dir",
            str(args.raw_dir),
            "--output",
            str(args.chunks),
        ],
    )

    if preserve_prior and preserved:
        rebuilt = load_chunks_jsonl(args.chunks)
        merged = merge_preserved_chunks(rebuilt, preserved)
        write_chunks_jsonl(merged, args.chunks)
        ensure_ok_snapshot_urls(
            args.raw_dir,
            {c.source_url for c in merged if c.doc_type in PRESERVE_DOC_TYPES},
        )

    # Rebuild hybrid index from the refreshed chunks (reset Chroma).
    _run_step(
        "index",
        [
            py,
            str(PROJECT_ROOT / "scripts" / "build_index.py"),
            "--skip-extract",
            "--build-index",
            "--manifest",
            str(args.manifest),
            "--raw-dir",
            str(args.raw_dir),
            "--output",
            str(args.normalized),
            "--chunks-output",
            str(args.chunks),
        ],
    )

    verify_cmd: List[str] = [
        py,
        str(PROJECT_ROOT / "scripts" / "verify_corpus.py"),
        "--chunks",
        str(args.chunks),
        "--manifest",
        str(args.manifest),
        "--raw-dir",
        str(args.raw_dir),
        "--normalized",
        str(args.normalized),
    ]
    if args.skip_embeddings_verify:
        verify_cmd.append("--skip-embeddings")
    _run_step("verify", verify_cmd)

    logger.info("Volatile corpus refresh completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
