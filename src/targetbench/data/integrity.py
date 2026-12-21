"""Check the raw snapshot against its manifest before a store is built.

:func:`verify_snapshot` enforces that the files on disk are exactly the
configured inventory: every configured Open Targets dataset, derived dataset
and figshare file is recorded in ``MANIFEST.json``, no manifest entry or file
on disk falls outside the configuration, and every file has the recorded size
and SHA-256 (hashed by streaming, so a same-size corruption is caught too).
An optional pin (``configs/snapshot-manifest.json``) must list exactly the
same relative paths, sizes and digests.

The snapshot fingerprint is the SHA-256 of a canonical JSON list of
``[path, bytes, sha256]`` (sorted by path) plus source and release. It holds
no URLs, fetch times or absolute paths, so it is identical on every machine
holding the same bytes.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from targetbench.data.snapshot import (
    MANIFEST_NAME,
    Manifest,
    SnapshotConfig,
    dataset_dir,
    sha256_file,
)
from targetbench.logging import get_logger

logger = get_logger(__name__)

PIN_SCHEMA = "targetbench.snapshot-pin/1"
# Leftovers of interrupted downloads; never part of a snapshot.
_PARTIAL_SUFFIXES = (".part", ".tmp")


class SnapshotIntegrityError(RuntimeError):
    """Raised when the raw snapshot differs from its manifest or pin."""


class MissingSnapshotFileError(SnapshotIntegrityError, FileNotFoundError):
    """Raised when a configured file or the manifest itself is missing."""


class PinnedFile(BaseModel):
    """One file of a pinned snapshot.

    Attributes
    ----------
    path : str
        Path relative to the raw data directory (POSIX separators).
    dataset : str
        Dataset or figshare source name.
    bytes : int
        Size in bytes.
    sha256 : str
        Hex SHA-256.
    """

    path: str
    dataset: str
    bytes: int
    sha256: str


class SnapshotPin(BaseModel):
    """Portable list of the files of a snapshot (``snapshot-manifest.json``).

    Attributes
    ----------
    schema_id : str
        Format identifier (``targetbench.snapshot-pin/1``).
    source : str
        Data source name.
    release : str
        Source release.
    pin_kind : {"retrospective", "preregistered"}
        ``retrospective`` when the digests were recorded from files already
        fetched and used, not committed before any result was seen.
    note : str
        How and when the pin was made.
    fingerprint : str
        :func:`snapshot_fingerprint` of ``files``.
    files : list[PinnedFile]
        Files sorted by path.
    """

    schema_id: str = Field(PIN_SCHEMA, alias="schema")
    source: str
    release: str
    pin_kind: Literal["retrospective", "preregistered"]
    note: str
    fingerprint: str
    files: list[PinnedFile]

    model_config = {"populate_by_name": True}


class SnapshotVerification(BaseModel):
    """Result of a successful :func:`verify_snapshot`.

    Attributes
    ----------
    fingerprint : str
        Snapshot fingerprint.
    n_files : int
        Number of verified files.
    total_bytes : int
        Their total size.
    pin : str or None
        ``pin_kind`` of the pin checked, or ``None`` when no pin was given.
    """

    fingerprint: str
    n_files: int
    total_bytes: int
    pin: str | None = None


def snapshot_fingerprint(
    source: str, release: str, files: dict[str, tuple[int, str]]
) -> str:
    """Return the portable fingerprint of a set of files.

    Parameters
    ----------
    source : str
        Data source name.
    release : str
        Source release.
    files : dict[str, tuple[int, str]]
        Relative path -> ``(bytes, sha256)``.

    Returns
    -------
    str
        Hex SHA-256 of the canonical JSON description.
    """
    payload = {
        "source": source,
        "release": release,
        "files": [[path, *files[path]] for path in sorted(files)],
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def manifest_fingerprint(manifest: Manifest) -> str:
    """Return the fingerprint of every file listed in a manifest.

    Parameters
    ----------
    manifest : Manifest
        Snapshot manifest.

    Returns
    -------
    str
        Fingerprint (see :func:`snapshot_fingerprint`).
    """
    return snapshot_fingerprint(
        manifest.source,
        manifest.release,
        {p: (e.bytes, e.sha256) for p, e in manifest.files.items()},
    )


def pin_from_manifest(
    manifest: Manifest,
    note: str,
    pin_kind: Literal["retrospective", "preregistered"] = "retrospective",
) -> SnapshotPin:
    """Build a portable pin from a manifest (no URLs, times or local paths).

    Parameters
    ----------
    manifest : Manifest
        Verified manifest.
    note : str
        How and when the pin was made.
    pin_kind : {"retrospective", "preregistered"}, optional
        Only ``preregistered`` when the pin was committed before any result.

    Returns
    -------
    SnapshotPin
        Pin with files sorted by path.
    """
    files = [
        PinnedFile(path=p, dataset=e.dataset, bytes=e.bytes, sha256=e.sha256)
        for p, e in sorted(manifest.files.items())
    ]
    return SnapshotPin(
        source=manifest.source,
        release=manifest.release,
        pin_kind=pin_kind,
        note=note,
        fingerprint=manifest_fingerprint(manifest),
        files=files,
    )


def write_pin(path: Path, pin: SnapshotPin) -> None:
    """Write a pin as stable, sorted JSON.

    Parameters
    ----------
    path : Path
        Destination, e.g. ``configs/snapshot-manifest.json``.
    pin : SnapshotPin
        Pin to write.
    """
    payload = pin.model_dump(mode="json", by_alias=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_pin(path: Path) -> SnapshotPin:
    """Read a pin and check that its fingerprint matches its file list.

    Parameters
    ----------
    path : Path
        Pin file.

    Returns
    -------
    SnapshotPin
        Validated pin.

    Raises
    ------
    SnapshotIntegrityError
        If the recorded fingerprint does not match the listed files.
    """
    pin = SnapshotPin.model_validate_json(path.read_text())
    if pin.schema_id != PIN_SCHEMA:
        raise SnapshotIntegrityError(f"{path}: unknown pin schema {pin.schema_id!r}")
    files = {f.path: (f.bytes, f.sha256) for f in pin.files}
    if len(files) != len(pin.files):
        raise SnapshotIntegrityError(f"{path}: duplicate paths")
    if snapshot_fingerprint(pin.source, pin.release, files) != pin.fingerprint:
        raise SnapshotIntegrityError(f"{path}: fingerprint does not match its files")
    return pin


def pinned_digests(pin: SnapshotPin | None) -> dict[str, str]:
    """Return relative path -> SHA-256 of a pin (empty without a pin).

    Parameters
    ----------
    pin : SnapshotPin or None
        Pin.

    Returns
    -------
    dict[str, str]
        Known digests.
    """
    return {} if pin is None else {f.path: f.sha256 for f in pin.files}


def _fetch_hint(name: str) -> str:
    return f"run `tbench fetch --dataset {name}`"


def _expected_layout(
    config: SnapshotConfig, raw_root: Path
) -> tuple[dict[str, str], dict[str, set[str]], dict[str, Path]]:
    """Return prefix -> name, exact figshare paths and directory per name."""
    prefixes: dict[str, str] = {}
    directories: dict[str, Path] = {}
    for name in [*config.datasets, *config.derived]:
        directory = dataset_dir(raw_root, config, name)
        prefixes[directory.relative_to(raw_root).as_posix() + "/"] = name
        directories[name] = directory
    exact: dict[str, set[str]] = {}
    for source in config.figshare:
        exact[source.name] = {f"{source.directory}/{f.name}" for f in source.files}
        directories[source.name] = raw_root / source.directory
    return prefixes, exact, directories


def _disk_files(directory: Path, raw_root: Path) -> set[str]:
    """Every regular file under ``directory``, relative to ``raw_root``."""
    if not directory.is_dir():
        return set()
    return {
        p.relative_to(raw_root).as_posix()
        for p in directory.rglob("*")
        # DuckDB's *.parquet glob also reads dotfiles.
        if p.is_file() and p.name != ".DS_Store"
    }


def _check_inventory(
    config: SnapshotConfig, raw_root: Path, manifest: Manifest
) -> None:
    """Exact configured inventory: no missing or extra entries or files."""
    prefixes, exact, directories = _expected_layout(config, raw_root)
    owner: dict[str, str] = {}
    extra_entries: list[str] = []
    for path, entry in manifest.files.items():
        name = next(
            (
                n
                for prefix, n in prefixes.items()
                if path.startswith(prefix) and "/" not in path[len(prefix) :]
            ),
            None,
        )
        if name is None:
            name = next((n for n, paths in exact.items() if path in paths), None)
        if name is None or entry.dataset != name or entry.path != path:
            extra_entries.append(path)
        else:
            owner[path] = name
    for name in config.names():
        recorded = {p for p, n in owner.items() if n == name}
        wanted = exact.get(name)
        missing = sorted(wanted - recorded) if wanted is not None else []
        if wanted is None and not recorded:
            missing = [f"{dataset_dir(raw_root, config, name).name}/*"]
        if missing:
            raise MissingSnapshotFileError(
                f"{name}: not in {MANIFEST_NAME}: {missing}; {_fetch_hint(name)}"
            )
    if extra_entries:
        raise SnapshotIntegrityError(
            f"{MANIFEST_NAME} lists files outside the configured snapshot: "
            f"{sorted(extra_entries)}"
        )
    for name in config.names():
        recorded = {p for p, n in owner.items() if n == name}
        on_disk = _disk_files(directories[name], raw_root)
        partial = sorted(p for p in on_disk if p.endswith(_PARTIAL_SUFFIXES))
        if partial:
            raise SnapshotIntegrityError(
                f"{name}: interrupted downloads on disk: {partial}; "
                f"delete them or {_fetch_hint(name)}"
            )
        absent = sorted(recorded - on_disk)
        if absent:
            raise MissingSnapshotFileError(
                f"{name}: files missing on disk: {absent}; {_fetch_hint(name)}"
            )
        extra = sorted(on_disk - recorded)
        if extra:
            raise SnapshotIntegrityError(
                f"{name}: files on disk not in {MANIFEST_NAME}: {extra}"
            )


def _check_pin(manifest: Manifest, pin: SnapshotPin) -> None:
    """The manifest must list exactly the pinned paths, sizes and digests."""
    if (pin.source, pin.release) != (manifest.source, manifest.release):
        raise SnapshotIntegrityError(
            f"pin is {pin.source} {pin.release}, manifest is "
            f"{manifest.source} {manifest.release}"
        )
    pinned = {f.path: (f.bytes, f.sha256) for f in pin.files}
    recorded = {p: (e.bytes, e.sha256) for p, e in manifest.files.items()}
    problems = {
        "missing": sorted(set(pinned) - set(recorded)),
        "extra": sorted(set(recorded) - set(pinned)),
        "different": sorted(
            p for p in set(pinned) & set(recorded) if pinned[p] != recorded[p]
        ),
    }
    problems = {k: v for k, v in problems.items() if v}
    if problems:
        raise SnapshotIntegrityError(f"manifest differs from the pin: {problems}")


def verify_snapshot(
    config: SnapshotConfig, raw_root: Path, pin: SnapshotPin | Path | None = None
) -> SnapshotVerification:
    """Verify the raw snapshot; nothing is written.

    Parameters
    ----------
    config : SnapshotConfig
        Snapshot configuration (the expected inventory).
    raw_root : Path
        Raw data directory holding ``MANIFEST.json``.
    pin : SnapshotPin or Path or None, optional
        Pin the manifest must match exactly.

    Returns
    -------
    SnapshotVerification
        Fingerprint and counts.

    Raises
    ------
    MissingSnapshotFileError
        The manifest or a configured file is missing.
    SnapshotIntegrityError
        Extra files or entries, wrong source or release, size or SHA-256
        mismatch, or a pin mismatch.
    """
    manifest_path = raw_root / MANIFEST_NAME
    if not manifest_path.exists():
        raise MissingSnapshotFileError(f"{manifest_path} not found; run `tbench fetch`")
    manifest = Manifest.model_validate_json(manifest_path.read_text())
    if (manifest.source, manifest.release) != (config.source, config.release):
        raise SnapshotIntegrityError(
            f"manifest is {manifest.source} {manifest.release}, config is "
            f"{config.source} {config.release}"
        )
    _check_inventory(config, raw_root, manifest)
    loaded = load_pin(pin) if isinstance(pin, Path) else pin
    if loaded is not None:
        _check_pin(manifest, loaded)
    for path, entry in sorted(manifest.files.items()):
        local = raw_root / path
        size = local.stat().st_size
        if size != entry.bytes:
            raise SnapshotIntegrityError(
                f"{path}: {size} bytes, manifest records {entry.bytes}"
            )
        if sha256_file(local) != entry.sha256:
            raise SnapshotIntegrityError(f"{path}: SHA-256 differs from the manifest")
    total = sum(e.bytes for e in manifest.files.values())
    result = SnapshotVerification(
        fingerprint=manifest_fingerprint(manifest),
        n_files=len(manifest.files),
        total_bytes=total,
        pin=loaded.pin_kind if loaded is not None else None,
    )
    logger.info(
        "snapshot verified: %d files, %.1f MB, fingerprint %s",
        result.n_files,
        total / 1e6,
        result.fingerprint[:12],
    )
    return result


def snapshot_meta(verification: SnapshotVerification) -> dict[str, Any]:
    """Return the ``meta`` rows recording a verification in the store.

    Parameters
    ----------
    verification : SnapshotVerification
        Result of :func:`verify_snapshot`.

    Returns
    -------
    dict[str, Any]
        ``snapshot_fingerprint``, ``snapshot_n_files``, ``snapshot_bytes``,
        ``snapshot_pin``.
    """
    return {
        "snapshot_fingerprint": verification.fingerprint,
        "snapshot_n_files": str(verification.n_files),
        "snapshot_bytes": str(verification.total_bytes),
        "snapshot_pin": verification.pin or "none",
    }
