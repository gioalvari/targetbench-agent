"""Download a frozen Open Targets release and record what was fetched.

The Open Targets FTP mirror serves each dataset as a directory of parquet
parts behind a plain Apache index page. :func:`fetch_snapshot` lists every
configured dataset, downloads the parts with streaming ``httpx`` requests
(skipping files already present with the expected size and, when the manifest
or a pin knows it, the expected SHA-256) and writes
``MANIFEST.json`` with URL, size, SHA-256, release and fetch time per file.
The same manifest also records figshare files
(:mod:`targetbench.data.figshare`) and datasets derived by column projection
(:mod:`targetbench.data.credible_set_stats`).
"""

import hashlib
import json
import re
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, TypeVar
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


class FigshareFile(BaseModel):
    """One file of a figshare article.

    Attributes
    ----------
    name : str
        File name as listed by the figshare API.
    cell_line : str or None
        Cell line the file describes (used by the Perturb-seq store tables).
    """

    name: str
    cell_line: str | None = None


class FigshareSource(BaseModel):
    """Files to download from one version of a figshare article.

    Attributes
    ----------
    name : str
        Short source name, also usable with ``tbench fetch --dataset``.
    article_id : int
        Figshare article id.
    version : int
        Article version (pinned so the snapshot stays frozen).
    licence : str
        Licence of the files, recorded in the docs and the store.
    citation : str
        Short citation shown in tool outputs.
    files : list[FigshareFile]
        Files to download.
    """

    name: str
    article_id: int
    version: int
    licence: str
    citation: str
    files: list[FigshareFile] = Field(min_length=1)

    @property
    def directory(self) -> str:
        """Return the raw sub-directory, ``figshare/<article>.v<version>``."""
        return f"figshare/{self.article_id}.v{self.version}"

    @property
    def release(self) -> str:
        """Return the source version recorded in manifests and outputs."""
        return f"figshare:{self.article_id}.v{self.version}"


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
    derived : list[str]
        Datasets derived from remote files by column projection (see
        :mod:`targetbench.data.credible_set_stats`); currently only
        ``credible_set_stats``.
    figshare : list[FigshareSource]
        Extra files from figshare articles.
    """

    source: str = "opentargets"
    release: str
    base_url: str
    max_dataset_bytes: int = 1_500_000_000
    datasets: list[str] = Field(min_length=1)
    derived: list[Literal["credible_set_stats"]] = Field(default_factory=list)
    figshare: list[FigshareSource] = Field(default_factory=list)

    def names(self) -> list[str]:
        """Return every fetchable name: datasets, derived and figshare sources.

        Returns
        -------
        list[str]
            Names in fetch order.
        """
        return [*self.datasets, *self.derived, *(f.name for f in self.figshare)]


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
    derived_from : dict[str, int] or None
        For derived files: upstream URL -> upstream size in bytes.
    note : str or None
        How a derived file was computed.
    """

    dataset: str
    path: str
    url: str
    bytes: int
    sha256: str
    release: str
    fetched_at: str
    derived_from: dict[str, int] | None = None
    note: str | None = None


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


def download_file(
    client: httpx.Client,
    url: str,
    dest: Path,
    expected: int | None = None,
    expected_sha256: str | None = None,
) -> bool:
    """Stream ``url`` to ``dest`` unless a verified copy already exists.

    A cached file is kept only when its size matches and, if a digest is
    known (from the manifest or the pin), its SHA-256 matches too; a cached
    file with a wrong digest is downloaded again. A download whose SHA-256
    differs from the known digest is discarded and raises, so a known digest
    is never replaced.

    Parameters
    ----------
    client : httpx.Client
        HTTP client.
    url : str
        Source URL.
    dest : Path
        Destination file; written via a ``.part`` sibling and renamed.
    expected : int, optional
        Known size in bytes; when omitted it is read with a ``HEAD`` request.
    expected_sha256 : str, optional
        Known hex SHA-256 of the file.

    Returns
    -------
    bool
        ``True`` if downloaded, ``False`` if skipped as already present.

    Raises
    ------
    OSError
        If the downloaded size differs from ``Content-Length`` or the SHA-256
        differs from ``expected_sha256``.
    """
    if expected is None:
        expected = remote_size(client, url)
    if dest.exists() and expected is not None and dest.stat().st_size == expected:
        if expected_sha256 is None or sha256_file(dest) == expected_sha256:
            logger.info("skip %s (already %d bytes)", dest.name, expected)
            return False
        logger.warning("%s: SHA-256 differs from the known digest, refetching", dest)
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
    if expected_sha256 is not None and sha256_file(part) != expected_sha256:
        part.unlink()
        raise OSError(f"{url}: SHA-256 differs from the known {expected_sha256}")
    part.replace(dest)
    logger.info("downloaded %s (%d bytes)", dest, got)
    return True


def known_sha256(manifest: Manifest, pinned: dict[str, str], rel: str) -> str | None:
    """Return the digest a file must have: pin first, then manifest.

    Parameters
    ----------
    manifest : Manifest
        Current manifest.
    pinned : dict[str, str]
        Relative path -> SHA-256 from a pin (may be empty).
    rel : str
        Path relative to the raw data directory.

    Returns
    -------
    str or None
        Known digest, or ``None`` for a file never recorded.

    Raises
    ------
    OSError
        If the pin and the manifest disagree.
    """
    previous = manifest.files.get(rel)
    pin = pinned.get(rel)
    if pin is not None and previous is not None and previous.sha256 != pin:
        raise OSError(f"{rel}: manifest SHA-256 differs from the pin")
    return pin or (previous.sha256 if previous is not None else None)


def record_file(manifest: Manifest, entry: ManifestEntry, known: str | None) -> None:
    """Add ``entry`` unless an identical file is already recorded.

    Parameters
    ----------
    manifest : Manifest
        Manifest updated in place.
    entry : ManifestEntry
        Entry describing the verified local file.
    known : str or None
        Digest the file had to match.

    Raises
    ------
    OSError
        If the file does not have the known digest.
    """
    if known is not None and entry.sha256 != known:
        raise OSError(f"{entry.path}: SHA-256 differs from the known {known}")
    previous = manifest.files.get(entry.path)
    if previous is not None and (previous.bytes, previous.sha256) == (
        entry.bytes,
        entry.sha256,
    ):
        return
    manifest.files[entry.path] = entry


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


def write_manifest(path: Path, manifest: Manifest) -> None:
    """Write ``MANIFEST.json`` (sorted keys, unset optional fields omitted).

    Parameters
    ----------
    path : Path
        Destination file.
    manifest : Manifest
        Manifest to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = manifest.model_dump(exclude_none=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def manifest_entry(
    raw_root: Path, dest: Path, dataset: str, url: str, release: str
) -> ManifestEntry:
    """Describe one local file (size and SHA-256 computed now).

    Parameters
    ----------
    raw_root : Path
        Raw data directory; the entry path is relative to it.
    dest : Path
        Local file.
    dataset : str
        Dataset or source name.
    url : str
        Source URL.
    release : str
        Source release identifier.

    Returns
    -------
    ManifestEntry
        New entry.
    """
    return ManifestEntry(
        dataset=dataset,
        path=dest.relative_to(raw_root).as_posix(),
        url=url,
        bytes=dest.stat().st_size,
        sha256=sha256_file(dest),
        release=release,
        fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def _fetch_dataset(
    http: httpx.Client,
    config: SnapshotConfig,
    raw_root: Path,
    dataset: str,
    manifest: Manifest,
    pinned: dict[str, str] | None = None,
) -> None:
    """Download one Open Targets dataset and add its files to ``manifest``."""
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
        rel = dest.relative_to(raw_root).as_posix()
        known = known_sha256(manifest, pinned or {}, rel)
        download_file(http, remote.url, dest, expected_sha256=known)
        entry = manifest_entry(raw_root, dest, dataset, remote.url, config.release)
        record_file(manifest, entry, known)


def fetch_snapshot(
    config: SnapshotConfig,
    raw_root: Path,
    datasets: Iterable[str] | None = None,
    client: httpx.Client | None = None,
    pin: Path | None = None,
) -> Manifest:
    """Download the configured datasets and update ``MANIFEST.json``.

    Parameters
    ----------
    config : SnapshotConfig
        Snapshot configuration.
    raw_root : Path
        Raw data directory; the manifest is written at its root.
    datasets : Iterable[str], optional
        Subset of :meth:`SnapshotConfig.names` (Open Targets datasets,
        derived datasets, figshare sources); all of them by default.
    client : httpx.Client, optional
        HTTP client (a new one is created and closed if omitted).
    pin : Path, optional
        Snapshot pin (``configs/snapshot-manifest.json``); its digests are
        enforced on cached and downloaded files.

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
    from targetbench.data.credible_set_stats import fetch_credible_set_stats
    from targetbench.data.figshare import fetch_figshare
    from targetbench.data.integrity import load_pin, pinned_digests

    selected = list(datasets) if datasets is not None else config.names()
    unknown = sorted(set(selected) - set(config.names()))
    if unknown:
        raise ValueError(f"Datasets not in the snapshot config: {unknown}")
    own_client = client is None
    http = client or httpx.Client(timeout=TIMEOUT, follow_redirects=True)
    manifest_path = raw_root / MANIFEST_NAME
    manifest = read_manifest(manifest_path, config)
    pinned = pinned_digests(load_pin(pin) if pin is not None else None)
    figshare = {source.name: source for source in config.figshare}
    try:
        for name in config.names():
            if name not in selected:
                continue
            if name in figshare:
                fetch_figshare(http, figshare[name], raw_root, manifest, pinned)
            elif name in config.derived:
                fetch_credible_set_stats(http, config, raw_root, manifest, pinned)
            else:
                _fetch_dataset(http, config, raw_root, name, manifest, pinned)
            write_manifest(manifest_path, manifest)
    finally:
        if own_client:
            http.close()
    return manifest
