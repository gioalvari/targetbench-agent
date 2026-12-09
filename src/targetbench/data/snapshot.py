"""Download a frozen Open Targets release and record what was fetched.

The Open Targets FTP mirror serves each dataset as a directory of parquet
parts behind a plain Apache index page. :func:`fetch_snapshot` lists every
configured dataset, downloads the parts with streaming ``httpx`` requests
(skipping files already present with the expected size) and writes
``MANIFEST.json`` with URL, size, SHA-256, release and fetch time per file.
"""

import hashlib
import json
import re
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar
from urllib.parse import urljoin

import httpx
import yaml
from pydantic import BaseModel, Field

from targetbench.logging import get_logger

logger = get_logger(__name__)

MANIFEST_NAME = "MANIFEST.json"
CHUNK_BYTES = 1 << 20
RETRIES = 5
RETRY_BACKOFF_S = 2.0
TIMEOUT = httpx.Timeout(60.0, connect=30.0)

_ROW_RE = re.compile(
    r'<a href="(?P<name>[^"?/]+\.parquet)">[^<]*</a></td>'
    r'<td align="right">[^<]*</td><td align="right">\s*(?P<size>[^<]*?)\s*</td>'
)
_SIZE_UNITS = {"K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}

T = TypeVar("T")


class SnapshotConfig(BaseModel):
    """Which release and datasets make up the frozen snapshot.

    Attributes
    ----------
    source : str
        Data source name, used as a sub-directory of the raw data dir.
    release : str
        Release identifier, e.g. ``"26.12"``.
    base_url : str
        URL of the release ``output/`` directory (with trailing slash).
    max_dataset_bytes : int
        Refuse to download a dataset whose index size exceeds this.
    datasets : list[str]
        Dataset directory names to download.
    """

    source: str = "opentargets"
    release: str
    base_url: str
    max_dataset_bytes: int = 1_500_000_000
    datasets: list[str] = Field(min_length=1)


class RemoteFile(BaseModel):
    """One parquet part listed in a dataset index page.

    Attributes
    ----------
    dataset : str
        Dataset directory name.
    name : str
        File name inside the dataset directory.
    url : str
        Absolute download URL.
    approx_bytes : int
        Size shown in the index page (rounded, e.g. ``4.6M``).
    """

    dataset: str
    name: str
    url: str
    approx_bytes: int


class ManifestEntry(BaseModel):
    """Provenance of one downloaded file.

    Attributes
    ----------
    dataset : str
        Dataset directory name.
    path : str
        Path relative to the raw data directory.
    url : str
        Source URL.
    bytes : int
        File size on disk.
    sha256 : str
        Hex SHA-256 of the file.
    release : str
        Source release identifier.
    fetched_at : str
        UTC ISO-8601 time the entry was written.
    """

    dataset: str
    path: str
    url: str
    bytes: int
    sha256: str
    release: str
    fetched_at: str


class Manifest(BaseModel):
    """All files of a snapshot, keyed by relative path.

    Attributes
    ----------
    source : str
        Data source name.
    release : str
        Source release identifier.
    files : dict[str, ManifestEntry]
        Entries keyed by path relative to the raw data directory.
    """

    source: str
    release: str
    files: dict[str, ManifestEntry] = Field(default_factory=dict)


class SnapshotTooLargeError(RuntimeError):
    """Raised when a dataset exceeds ``max_dataset_bytes``."""


def load_snapshot_config(path: Path) -> SnapshotConfig:
    """Read a snapshot YAML config.

    Parameters
    ----------
    path : Path
        YAML file, e.g. ``configs/snapshot.yaml``.

    Returns
    -------
    SnapshotConfig
        Validated configuration.
    """
    return SnapshotConfig.model_validate(yaml.safe_load(path.read_text()))


def parse_size(text: str) -> int:
    """Convert an Apache index size such as ``4.6M`` to bytes.

    Parameters
    ----------
    text : str
        Size column text (``-`` for directories).

    Returns
    -------
    int
        Approximate size in bytes (0 when unknown).
    """
    text = text.strip()
    if not text or text == "-":
        return 0
    unit = text[-1].upper()
    if unit in _SIZE_UNITS:
        return int(float(text[:-1]) * _SIZE_UNITS[unit])
    return int(float(text))


def parse_index(html: str) -> list[tuple[str, int]]:
    """Extract parquet file names and approximate sizes from an index page.

    Parameters
    ----------
    html : str
        Apache ``mod_autoindex`` HTML.

    Returns
    -------
    list[tuple[str, int]]
        ``(file name, approximate bytes)`` sorted by name.
    """
    rows = {m["name"]: parse_size(m["size"]) for m in _ROW_RE.finditer(html)}
    return sorted(rows.items())


def _with_retries(action: Callable[[], T], what: str) -> T:
    """Run ``action``, retrying transient network errors with backoff."""
    for attempt in range(1, RETRIES + 1):
        try:
            return action()
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None and status < 500:
                raise
            if attempt == RETRIES:
                raise
            delay = RETRY_BACKOFF_S * attempt
            logger.warning(
                "%s failed (%s), retry %d in %.0fs", what, exc, attempt, delay
            )
            time.sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


def list_dataset(
    client: httpx.Client, config: SnapshotConfig, dataset: str
) -> list[RemoteFile]:
    """List the parquet parts of one dataset.

    Parameters
    ----------
    client : httpx.Client
        HTTP client.
    config : SnapshotConfig
        Snapshot configuration (provides the base URL).
    dataset : str
        Dataset directory name.

    Returns
    -------
    list[RemoteFile]
        Parquet parts, sorted by name.

    Raises
    ------
    ValueError
        If the index lists no parquet file.
    """
    url = urljoin(config.base_url, f"{dataset}/")

    def get() -> str:
        response = client.get(url)
        response.raise_for_status()
        return response.text

    rows = parse_index(_with_retries(get, f"GET {url}"))
    if not rows:
        raise ValueError(f"No parquet files listed at {url}")
    return [
        RemoteFile(dataset=dataset, name=name, url=urljoin(url, name), approx_bytes=n)
        for name, n in rows
    ]


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 of a file.

    Parameters
    ----------
    path : Path
        File to hash.

    Returns
    -------
    str
        Hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remote_size(client: httpx.Client, url: str) -> int | None:
    """Return the ``Content-Length`` of a URL, if the server reports it.

    Parameters
    ----------
    client : httpx.Client
        HTTP client.
    url : str
        File URL.

    Returns
    -------
    int or None
        Size in bytes, or ``None`` when unknown.
    """

    def head() -> httpx.Response:
        response = client.head(url)
        response.raise_for_status()
        return response

    length = _with_retries(head, f"HEAD {url}").headers.get("content-length")
    return int(length) if length is not None else None


def download_file(client: httpx.Client, url: str, dest: Path) -> bool:
    """Stream ``url`` to ``dest`` unless a file of the same size exists.

    Parameters
    ----------
    client : httpx.Client
        HTTP client.
    url : str
        Source URL.
    dest : Path
        Destination file; written via a ``.part`` sibling and renamed.

    Returns
    -------
    bool
        ``True`` if downloaded, ``False`` if skipped as already present.

    Raises
    ------
    OSError
        If the downloaded size differs from ``Content-Length``.
    """
    expected = remote_size(client, url)
    if dest.exists() and expected is not None and dest.stat().st_size == expected:
        logger.info("skip %s (already %d bytes)", dest.name, expected)
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")

    def stream() -> None:
        with client.stream("GET", url) as response:
            response.raise_for_status()
            with part.open("wb") as handle:
                for chunk in response.iter_bytes(CHUNK_BYTES):
                    handle.write(chunk)

    _with_retries(stream, f"GET {url}")
    got = part.stat().st_size
    if expected is not None and got != expected:
        part.unlink()
        raise OSError(f"{url}: got {got} bytes, expected {expected}")
    part.replace(dest)
    logger.info("downloaded %s (%d bytes)", dest, got)
    return True


def read_manifest(path: Path, config: SnapshotConfig) -> Manifest:
    """Load an existing manifest or start an empty one.

    Parameters
    ----------
    path : Path
        ``MANIFEST.json`` location.
    config : SnapshotConfig
        Snapshot whose source and release a new manifest records.

    Returns
    -------
    Manifest
        Existing manifest, or an empty one.
    """
    if path.exists():
        return Manifest.model_validate_json(path.read_text())
    return Manifest(source=config.source, release=config.release)


def dataset_dir(raw_root: Path, config: SnapshotConfig, dataset: str) -> Path:
    """Return the local directory of one dataset.

    Parameters
    ----------
    raw_root : Path
        Raw data directory (``data/raw``).
    config : SnapshotConfig
        Snapshot configuration.
    dataset : str
        Dataset name.

    Returns
    -------
    Path
        ``<raw_root>/<source>/<release>/<dataset>``.
    """
    return raw_root / config.source / config.release / dataset


def fetch_snapshot(
    config: SnapshotConfig,
    raw_root: Path,
    datasets: Iterable[str] | None = None,
    client: httpx.Client | None = None,
) -> Manifest:
    """Download the configured datasets and update ``MANIFEST.json``.

    Parameters
    ----------
    config : SnapshotConfig
        Snapshot configuration.
    raw_root : Path
        Raw data directory; the manifest is written at its root.
    datasets : Iterable[str], optional
        Subset of ``config.datasets``; all of them by default.
    client : httpx.Client, optional
        HTTP client (a new one is created and closed if omitted).

    Returns
    -------
    Manifest
        The updated manifest.

    Raises
    ------
    ValueError
        If a requested dataset is not in the configuration.
    SnapshotTooLargeError
        If a dataset exceeds ``config.max_dataset_bytes``.
    """
    selected = list(datasets) if datasets is not None else list(config.datasets)
    unknown = sorted(set(selected) - set(config.datasets))
    if unknown:
        raise ValueError(f"Datasets not in the snapshot config: {unknown}")
    own_client = client is None
    http = client or httpx.Client(timeout=TIMEOUT, follow_redirects=True)
    manifest_path = raw_root / MANIFEST_NAME
    manifest = read_manifest(manifest_path, config)
    try:
        for dataset in selected:
            files = list_dataset(http, config, dataset)
            total = sum(f.approx_bytes for f in files)
            if total > config.max_dataset_bytes:
                raise SnapshotTooLargeError(
                    f"{dataset}: ~{total / 1e9:.2f} GB exceeds "
                    f"{config.max_dataset_bytes / 1e9:.2f} GB"
                )
            logger.info("%s: %d files, ~%.1f MB", dataset, len(files), total / 1e6)
            target_dir = dataset_dir(raw_root, config, dataset)
            for remote in files:
                dest = target_dir / remote.name
                download_file(http, remote.url, dest)
                rel = dest.relative_to(raw_root).as_posix()
                previous = manifest.files.get(rel)
                size = dest.stat().st_size
                if previous is not None and previous.bytes == size:
                    continue
                manifest.files[rel] = ManifestEntry(
                    dataset=dataset,
                    path=rel,
                    url=remote.url,
                    bytes=size,
                    sha256=sha256_file(dest),
                    release=config.release,
                    fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
                )
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(
                json.dumps(manifest.model_dump(), indent=2, sort_keys=True) + "\n"
            )
    finally:
        if own_client:
            http.close()
    return manifest
