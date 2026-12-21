"""Download pinned files from a figshare article version.

The figshare API (``/v2/articles/<id>/versions/<v>``) lists every file of an
article version with its size, download URL and MD5. :func:`fetch_figshare`
downloads the configured files to ``<raw>/figshare/<id>.v<version>/``,
checks size and MD5, and records them in the snapshot manifest.
"""

import hashlib
from pathlib import Path
from typing import Any

import httpx

from targetbench.data.snapshot import (
    CHUNK_BYTES,
    FigshareSource,
    Manifest,
    _with_retries,
    download_file,
    known_sha256,
    manifest_entry,
    record_file,
)
from targetbench.logging import get_logger

logger = get_logger(__name__)

API_URL = "https://api.figshare.com/v2/articles/{article_id}/versions/{version}"


def md5_file(path: Path) -> str:
    """Return the hex MD5 of a file (figshare publishes MD5 checksums).

    Parameters
    ----------
    path : Path
        File to hash.

    Returns
    -------
    str
        Hex digest.
    """
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_article_files(
    client: httpx.Client, source: FigshareSource
) -> dict[str, dict[str, Any]]:
    """Return the files of the pinned article version, keyed by name.

    Parameters
    ----------
    client : httpx.Client
        HTTP client.
    source : FigshareSource
        Article id and version.

    Returns
    -------
    dict[str, dict]
        API file records (``name``, ``size``, ``download_url``,
        ``computed_md5``).
    """
    url = API_URL.format(article_id=source.article_id, version=source.version)

    def get() -> list[dict[str, Any]]:
        response = client.get(url)
        response.raise_for_status()
        files: list[dict[str, Any]] = response.json()["files"]
        return files

    return {f["name"]: f for f in _with_retries(get, f"GET {url}")}


def fetch_figshare(
    client: httpx.Client,
    source: FigshareSource,
    raw_root: Path,
    manifest: Manifest,
    pinned: dict[str, str] | None = None,
) -> None:
    """Download the configured files of one figshare article version.

    Parameters
    ----------
    client : httpx.Client
        HTTP client.
    source : FigshareSource
        Pinned article and files.
    raw_root : Path
        Raw data directory.
    manifest : Manifest
        Manifest updated in place.
    pinned : dict[str, str], optional
        Relative path -> SHA-256 from the snapshot pin.

    Raises
    ------
    ValueError
        If a configured file is not in the article version.
    OSError
        If a file does not match the published MD5 or the known SHA-256.
    """
    remote = list_article_files(client, source)
    missing = sorted({f.name for f in source.files} - set(remote))
    if missing:
        raise ValueError(f"{source.release}: files not in the article: {missing}")
    directory = raw_root / source.directory
    for wanted in source.files:
        record = remote[wanted.name]
        dest = directory / wanted.name
        url = record["download_url"]
        rel = dest.relative_to(raw_root).as_posix()
        known = known_sha256(manifest, pinned or {}, rel)
        logger.info("%s: %s (%d bytes)", source.name, wanted.name, record["size"])
        download_file(
            client, url, dest, expected=int(record["size"]), expected_sha256=known
        )
        expected_md5 = record.get("computed_md5") or record.get("supplied_md5")
        if expected_md5 and md5_file(dest) != expected_md5:
            dest.unlink()
            raise OSError(f"{url}: MD5 differs from figshare's {expected_md5}")
        entry = manifest_entry(raw_root, dest, source.name, url, source.release)
        record_file(manifest, entry, known)
