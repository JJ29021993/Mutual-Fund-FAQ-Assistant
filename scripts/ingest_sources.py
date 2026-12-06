"""Phase 1 (Task 1): Offline Source Acquisition & Snapshotter.

Fetches HTML pages and official AMC/AMFI/SEBI/Groww documents declared in
`data/manifest/sources_manifest.json` using `httpx` with polite retries/backoff,
strict per-hop redirect domain allowlist enforcement, optional Playwright
fallback for JS-rendered pages, and SHA-256 + ISO-date metadata recording
in `data/raw/`.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urljoin, urlparse

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings, is_url_allowed  # noqa: E402
from backend.app.manifest_schema import SourcesManifest, load_sources_manifest  # noqa: E402

logger = logging.getLogger("ingest_sources")

USER_AGENT = (
    "MutualFundFAQAssistant/1.0 "
    "(Facts-Only Educational RAG Snapshotter; +https://amfiindia.com)"
)
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
MAX_REDIRECTS = 5
DEFAULT_TIMEOUT_SECONDS = 25.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_CONCURRENCY = 4


class DisallowedRedirectError(ValueError):
    """Raised when an HTTP redirect targets a URL outside ALLOWED_DOMAINS."""


@dataclass
class FetchTarget:
    """A deduplicated URL target derived from sources_manifest.json."""

    snapshot_id: str
    url: str
    linked_schemes: List[str] = field(default_factory=list)
    roles: List[str] = field(default_factory=list)
    source_ids: List[str] = field(default_factory=list)


@dataclass
class SnapshotRecord:
    """Fetch metadata recorded alongside every raw snapshot in data/raw/."""

    snapshot_id: str
    requested_url: str
    source_url: str
    redirect_chain: List[str]
    fetched_at: str  # ISO date YYYY-MM-DD
    fetched_at_utc: str
    http_status: Optional[int]
    content_type: Optional[str]
    byte_length: int
    sha256: Optional[str]
    raw_file: Optional[str]
    fetch_method: str
    ok: bool
    error: Optional[str]
    linked_schemes: List[str]
    roles: List[str]
    source_ids: List[str]


def _slugify_url(url: str) -> str:
    """Create a deterministic, filesystem-safe snapshot ID from a URL."""
    parsed = urlparse(url)
    host = (parsed.hostname or "unknown").replace("www.", "")
    path = parsed.path.strip("/") or "index"
    raw = f"{host}__{path}"
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_").lower()
    url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:8]
    return f"{slug[:80]}__{url_hash}"


def _extension_for_content_type(content_type: Optional[str], url: str) -> str:
    ct = (content_type or "").lower()
    if "pdf" in ct or urlparse(url).path.lower().endswith(".pdf"):
        return ".pdf"
    if "json" in ct:
        return ".json"
    if "html" in ct or "xml" in ct or not ct:
        return ".html"
    return ".bin"


def _looks_like_js_shell(content: bytes, content_type: Optional[str]) -> bool:
    """Heuristic detecting empty JS shells that benefit from Playwright rendering."""
    ct = (content_type or "").lower()
    if "html" not in ct:
        return False
    if len(content) < 600:
        return True
    text_sample = content[:4000].decode("utf-8", errors="ignore").lower()
    shell_markers = (
        "enable javascript to run this app",
        "you need to enable javascript",
        "__next_error__",
    )
    return any(marker in text_sample for marker in shell_markers)


def build_fetch_targets(
    manifest: SourcesManifest,
    *,
    only_groww: bool = False,
    only_official: bool = False,
) -> List[FetchTarget]:
    """Build a deduplicated list of allowlisted URL targets from the manifest."""
    targets_by_url: Dict[str, FetchTarget] = {}

    def _register(
        url: str,
        *,
        scheme_slug: Optional[str] = None,
        role: str,
        source_id: Optional[str] = None,
    ) -> None:
        if not is_url_allowed(url):
            raise ValueError(f"Manifest contains disallowed URL: {url}")
        if url not in targets_by_url:
            targets_by_url[url] = FetchTarget(
                snapshot_id=_slugify_url(url),
                url=url,
            )
        target = targets_by_url[url]
        if scheme_slug and scheme_slug not in target.linked_schemes:
            target.linked_schemes.append(scheme_slug)
        if role not in target.roles:
            target.roles.append(role)
        if source_id and source_id not in target.source_ids:
            target.source_ids.append(source_id)

    for scheme in manifest.schemes:
        if not only_official:
            _register(
                str(scheme.reference_groww_url),
                scheme_slug=scheme.scheme_slug,
                role="reference_groww",
            )
        if not only_groww:
            _register(
                str(scheme.official_scheme_url),
                scheme_slug=scheme.scheme_slug,
                role="official_scheme",
            )
            _register(
                str(scheme.sid_kim_url),
                scheme_slug=scheme.scheme_slug,
                role="sid_kim",
            )
            _register(
                str(scheme.factsheet_url),
                scheme_slug=scheme.scheme_slug,
                role="factsheet",
            )

    if not only_groww:
        for doc in manifest.procedural_and_regulatory_sources:
            _register(
                str(doc.source_url),
                role=doc.doc_type,
                source_id=doc.source_id,
            )

    return list(targets_by_url.values())


async def fetch_with_allowlisted_redirects(
    client: httpx.AsyncClient,
    url: str,
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    max_redirects: int = MAX_REDIRECTS,
    backoff_base: float = 1.0,
) -> Tuple[httpx.Response, str, List[str]]:
    """Fetch a URL while validating every redirect hop against ALLOWED_DOMAINS."""
    if not is_url_allowed(url):
        raise DisallowedRedirectError(f"Initial URL is not allowlisted: {url}")

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        current_url = url
        redirect_chain: List[str] = [url]
        try:
            for hop in range(max_redirects + 1):
                response = await client.get(current_url, follow_redirects=False)

                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location:
                        return response, current_url, redirect_chain
                    next_url = urljoin(current_url, location)
                    if not is_url_allowed(next_url):
                        raise DisallowedRedirectError(
                            f"Blocked redirect from '{current_url}' to disallowed URL '{next_url}'"
                        )
                    if hop == max_redirects:
                        raise httpx.TooManyRedirects(
                            f"Exceeded {max_redirects} redirects starting from {url}"
                        )
                    redirect_chain.append(next_url)
                    current_url = next_url
                    continue

                if response.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries - 1:
                    delay = backoff_base * (2**attempt)
                    logger.warning(
                        "Retryable HTTP %s for %s (attempt %d/%d); sleeping %.1fs",
                        response.status_code,
                        current_url,
                        attempt + 1,
                        max_retries,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    break

                return response, current_url, redirect_chain
        except DisallowedRedirectError:
            raise
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                delay = backoff_base * (2**attempt)
                logger.warning(
                    "Transient network error for %s (%s); retry %d/%d in %.1fs",
                    current_url,
                    type(exc).__name__,
                    attempt + 1,
                    max_retries,
                    delay,
                )
                await asyncio.sleep(delay)
            else:
                raise

    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Exhausted retries for {url}")


async def _fetch_via_playwright(url: str, timeout_seconds: float) -> Tuple[bytes, str, int]:
    """Optional Playwright fallback for dynamically rendered pages."""
    from playwright.async_api import async_playwright  # type: ignore[import-not-found]

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        try:
            page = await browser.new_page(user_agent=USER_AGENT)
            response = await page.goto(
                url,
                wait_until="networkidle",
                timeout=int(timeout_seconds * 1000),
            )
            final_url = page.url
            if not is_url_allowed(final_url):
                raise DisallowedRedirectError(
                    f"Playwright navigation landed on disallowed URL: {final_url}"
                )
            html = await page.content()
            status = response.status if response else 200
            return html.encode("utf-8"), final_url, status
        finally:
            await browser.close()


async def snapshot_target(
    client: httpx.AsyncClient,
    target: FetchTarget,
    raw_dir: Path,
    *,
    semaphore: asyncio.Semaphore,
    max_retries: int = DEFAULT_MAX_RETRIES,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    use_playwright_fallback: bool = False,
    backoff_base: float = 1.0,
) -> SnapshotRecord:
    """Fetch a single target, save raw bytes + sidecar metadata, and return SnapshotRecord."""
    now_utc = datetime.now(timezone.utc)
    fetched_at = now_utc.strftime("%Y-%m-%d")
    fetched_at_utc = now_utc.isoformat()

    async with semaphore:
        try:
            response, canonical_url, redirect_chain = await fetch_with_allowlisted_redirects(
                client,
                target.url,
                max_retries=max_retries,
                backoff_base=backoff_base,
            )
            content = response.content
            content_type = response.headers.get("content-type")
            status_code = response.status_code
            fetch_method = "httpx"

            if (
                use_playwright_fallback
                and status_code == 200
                and _looks_like_js_shell(content, content_type)
            ):
                try:
                    pw_content, pw_final_url, pw_status = await _fetch_via_playwright(
                        canonical_url, timeout_seconds
                    )
                    content = pw_content
                    canonical_url = pw_final_url
                    status_code = pw_status
                    content_type = "text/html; charset=utf-8"
                    fetch_method = "playwright"
                except ImportError:
                    logger.info(
                        "Playwright not installed; keeping httpx snapshot for %s", canonical_url
                    )

            ok = 200 <= status_code < 300 and len(content) > 0
            sha256_hex: Optional[str] = None
            raw_rel_path: Optional[str] = None
            error_msg: Optional[str] = None if ok else f"HTTP {status_code}"

            if ok:
                sha256_hex = hashlib.sha256(content).hexdigest()
                ext = _extension_for_content_type(content_type, canonical_url)
                raw_file_path = raw_dir / f"{target.snapshot_id}{ext}"
                raw_file_path.write_bytes(content)
                raw_rel_path = raw_file_path.name

            record = SnapshotRecord(
                snapshot_id=target.snapshot_id,
                requested_url=target.url,
                source_url=canonical_url,
                redirect_chain=redirect_chain,
                fetched_at=fetched_at,
                fetched_at_utc=fetched_at_utc,
                http_status=status_code,
                content_type=content_type,
                byte_length=len(content),
                sha256=sha256_hex,
                raw_file=raw_rel_path,
                fetch_method=fetch_method,
                ok=ok,
                error=error_msg,
                linked_schemes=list(target.linked_schemes),
                roles=list(target.roles),
                source_ids=list(target.source_ids),
            )
        except DisallowedRedirectError as exc:
            logger.error("Security block for %s: %s", target.url, exc)
            record = SnapshotRecord(
                snapshot_id=target.snapshot_id,
                requested_url=target.url,
                source_url=target.url,
                redirect_chain=[target.url],
                fetched_at=fetched_at,
                fetched_at_utc=fetched_at_utc,
                http_status=None,
                content_type=None,
                byte_length=0,
                sha256=None,
                raw_file=None,
                fetch_method="httpx",
                ok=False,
                error=f"blocked_redirect: {exc}",
                linked_schemes=list(target.linked_schemes),
                roles=list(target.roles),
                source_ids=list(target.source_ids),
            )
        except Exception as exc:
            logger.warning("Failed to fetch %s: %s: %s", target.url, type(exc).__name__, exc)
            record = SnapshotRecord(
                snapshot_id=target.snapshot_id,
                requested_url=target.url,
                source_url=target.url,
                redirect_chain=[target.url],
                fetched_at=fetched_at,
                fetched_at_utc=fetched_at_utc,
                http_status=None,
                content_type=None,
                byte_length=0,
                sha256=None,
                raw_file=None,
                fetch_method="httpx",
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                linked_schemes=list(target.linked_schemes),
                roles=list(target.roles),
                source_ids=list(target.source_ids),
            )

        sidecar_path = raw_dir / f"{target.snapshot_id}.meta.json"
        sidecar_path.write_text(
            json.dumps(asdict(record), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return record


def merge_snapshot_metadata(
    existing: Dict[str, Any],
    incoming: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge refreshed snapshots into prior metadata by ``snapshot_id``.

    Partial refreshes (e.g. Groww scheme pages only) must not drop procedural /
    regulatory snapshot rows needed by the chunker and ``verify_corpus``.
    """
    by_id: Dict[str, Dict[str, Any]] = {}
    for snap in existing.get("snapshots", []):
        snap_id = snap.get("snapshot_id")
        if snap_id:
            by_id[snap_id] = snap
    for snap in incoming.get("snapshots", []):
        snap_id = snap.get("snapshot_id")
        if snap_id:
            by_id[snap_id] = snap

    snapshots = list(by_id.values())
    succeeded = sum(1 for s in snapshots if s.get("ok"))
    failed = len(snapshots) - succeeded
    return {
        "run_date": incoming.get("run_date") or existing.get("run_date"),
        "run_timestamp_utc": incoming.get("run_timestamp_utc")
        or existing.get("run_timestamp_utc"),
        "manifest_version": incoming.get("manifest_version")
        or existing.get("manifest_version"),
        "total_targets": len(snapshots),
        "succeeded": succeeded,
        "failed": failed,
        "snapshots": snapshots,
        "merged": True,
        "last_partial_refresh": {
            "run_date": incoming.get("run_date"),
            "total_targets": incoming.get("total_targets"),
            "succeeded": incoming.get("succeeded"),
            "failed": incoming.get("failed"),
        },
    }


async def run_ingestion(
    manifest_path: Path,
    raw_dir: Path,
    *,
    only_groww: bool = False,
    only_official: bool = False,
    limit: Optional[int] = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    concurrency: int = DEFAULT_CONCURRENCY,
    use_playwright_fallback: bool = False,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    backoff_base: float = 1.0,
    merge_metadata: bool = False,
) -> Dict[str, Any]:
    """Execute full source snapshot acquisition and write data/raw/snapshot_metadata.json."""
    manifest = load_sources_manifest(manifest_path)
    targets = build_fetch_targets(
        manifest,
        only_groww=only_groww,
        only_official=only_official,
    )
    if limit is not None:
        targets = targets[:limit]

    raw_dir.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(concurrency)

    client_kwargs: Dict[str, Any] = {
        "headers": {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/pdf,*/*;q=0.8",
            "Accept-Language": "en-IN,en;q=0.9",
        },
        "timeout": httpx.Timeout(timeout_seconds),
        "follow_redirects": False,
    }
    if transport is not None:
        client_kwargs["transport"] = transport

    async with httpx.AsyncClient(**client_kwargs) as client:
        tasks = [
            snapshot_target(
                client,
                target,
                raw_dir,
                semaphore=semaphore,
                max_retries=max_retries,
                timeout_seconds=timeout_seconds,
                use_playwright_fallback=use_playwright_fallback,
                backoff_base=backoff_base,
            )
            for target in targets
        ]
        records = await asyncio.gather(*tasks)

    now_utc = datetime.now(timezone.utc)
    succeeded = sum(1 for r in records if r.ok)
    failed = len(records) - succeeded

    summary: Dict[str, Any] = {
        "run_date": now_utc.strftime("%Y-%m-%d"),
        "run_timestamp_utc": now_utc.isoformat(),
        "manifest_version": manifest.manifest_version,
        "total_targets": len(records),
        "succeeded": succeeded,
        "failed": failed,
        "snapshots": [asdict(r) for r in records],
    }

    metadata_index_path = raw_dir / "snapshot_metadata.json"
    if merge_metadata and metadata_index_path.exists():
        try:
            existing = json.loads(metadata_index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {"snapshots": []}
        summary = merge_snapshot_metadata(existing, summary)
        logger.info(
            "Merged snapshot metadata: %d total rows (%d succeeded)",
            summary["total_targets"],
            summary["succeeded"],
        )

    metadata_index_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch and snapshot allowlisted mutual fund sources into data/raw/."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=get_settings().sources_manifest_path,
        help="Path to sources_manifest.json",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw",
        help="Directory where raw snapshots and metadata JSON are stored",
    )
    parser.add_argument(
        "--only-groww",
        action="store_true",
        help="Only fetch Groww reference scheme pages",
    )
    parser.add_argument(
        "--only-official",
        action="store_true",
        help="Only fetch official AMC, AMFI, SEBI, and MF Central sources",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of URLs fetched (useful for smoke runs)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="Per-request timeout in seconds",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help="Maximum retry attempts for transient failures",
    )
    parser.add_argument(
        "--use-playwright-fallback",
        action="store_true",
        help="Attempt Playwright rendering if an HTML page looks like an empty JS shell",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List deduplicated targets without issuing HTTP requests",
    )
    parser.add_argument(
        "--merge-metadata",
        action="store_true",
        help=(
            "Merge fetched snapshots into existing snapshot_metadata.json by "
            "snapshot_id (required for partial Groww-only refreshes)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)

    if args.dry_run:
        manifest = load_sources_manifest(args.manifest)
        targets = build_fetch_targets(
            manifest,
            only_groww=args.only_groww,
            only_official=args.only_official,
        )
        if args.limit is not None:
            targets = targets[: args.limit]
        print(f"Dry run: {len(targets)} unique allowlisted targets:")
        for t in targets:
            print(f"  - [{', '.join(t.roles)}] {t.url}")
        return 0

    # Partial Groww refreshes default to merge so procedural snapshots are kept.
    merge_metadata = args.merge_metadata or args.only_groww
    summary = asyncio.run(
        run_ingestion(
            manifest_path=args.manifest,
            raw_dir=args.raw_dir,
            only_groww=args.only_groww,
            only_official=args.only_official,
            limit=args.limit,
            timeout_seconds=args.timeout,
            max_retries=args.max_retries,
            use_playwright_fallback=args.use_playwright_fallback,
            merge_metadata=merge_metadata,
        )
    )
    logger.info(
        "Ingestion complete: %d/%d succeeded, %d failed. Metadata written to %s",
        summary["succeeded"],
        summary["total_targets"],
        summary["failed"],
        args.raw_dir / "snapshot_metadata.json",
    )
    return 0 if summary["succeeded"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
