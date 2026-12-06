"""Phase 7: Daily volatile corpus refresh (NAV / AUM) entrypoint.

Orchestrates: optional Groww scheme-page re-ingest → normalize → chunks →
Chroma + BM25 → ``verify_corpus.py``. Fails closed on verify errors so CI never
publishes a bad corpus. Does **not** call Groq/LLM.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings  # noqa: E402

logger = logging.getLogger("refresh_volatile")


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
