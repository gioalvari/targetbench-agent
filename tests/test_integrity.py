"""Tests for the snapshot verification run before every store build."""

import json
import shutil
from pathlib import Path

import pytest

from targetbench.data.integrity import (
    PIN_SCHEMA,
    MissingSnapshotFileError,
    SnapshotIntegrityError,
    load_pin,
    manifest_fingerprint,
    pin_from_manifest,
    verify_snapshot,
    write_pin,
)
from targetbench.data.snapshot import (
    MANIFEST_NAME,
    Manifest,
    SnapshotConfig,
    load_snapshot_config,
    read_manifest,
)
from targetbench.store import Store, build_store
from tests import synthetic

REPO = Path(__file__).resolve().parents[1]
K562 = f"{synthetic.FIGSHARE.directory}/k562.h5ad"
TARGET = f"opentargets/{synthetic.RELEASE}/target/part-00000.parquet"


@pytest.fixture
def raw(raw_root: Path, tmp_path: Path) -> Path:
    """Private copy of the synthetic raw snapshot (tests may damage it)."""
    copy = tmp_path / "raw"
    shutil.copytree(raw_root, copy)
    return copy


def _manifest(raw: Path) -> Manifest:
    return read_manifest(raw / MANIFEST_NAME, synthetic.config())


def test_verify_passes_and_is_portable(raw_root: Path, raw: Path) -> None:
    a = verify_snapshot(synthetic.config(), raw_root)
    b = verify_snapshot(synthetic.config(), raw)
    assert a.fingerprint == b.fingerprint == manifest_fingerprint(_manifest(raw))
    assert a.n_files == len(_manifest(raw).files) and a.pin is None


def test_missing_manifest(tmp_path: Path) -> None:
    with pytest.raises(MissingSnapshotFileError, match="tbench fetch"):
        verify_snapshot(synthetic.config(), tmp_path)


def test_missing_file_on_disk(raw: Path) -> None:
    (raw / TARGET).unlink()
    with pytest.raises(FileNotFoundError, match="tbench fetch --dataset target"):
        verify_snapshot(synthetic.config(), raw)


def test_missing_configured_figshare_file(raw: Path) -> None:
    manifest = _manifest(raw)
    del manifest.files[K562]
    (raw / MANIFEST_NAME).write_text(manifest.model_dump_json())
    (raw / K562).unlink()
    with pytest.raises(MissingSnapshotFileError, match="--dataset screens"):
        verify_snapshot(synthetic.config(), raw)


@pytest.mark.parametrize("name", ["part-00001.parquet", ".hidden.parquet"])
def test_extra_file_on_disk(raw: Path, name: str) -> None:
    (raw / TARGET).with_name(name).write_bytes(b"extra")
    with pytest.raises(SnapshotIntegrityError, match="not in MANIFEST"):
        verify_snapshot(synthetic.config(), raw)


def test_leftover_partial_download(raw: Path) -> None:
    (raw / (TARGET + ".part")).write_bytes(b"x")
    with pytest.raises(SnapshotIntegrityError, match="interrupted"):
        verify_snapshot(synthetic.config(), raw)


def test_extra_manifest_entry(raw: Path) -> None:
    manifest = _manifest(raw)
    entry = manifest.files[TARGET].model_copy(
        update={"dataset": "other", "path": "opentargets/test/other/x.parquet"}
    )
    manifest.files[entry.path] = entry
    (raw / MANIFEST_NAME).write_text(manifest.model_dump_json())
    with pytest.raises(SnapshotIntegrityError, match="outside the configured"):
        verify_snapshot(synthetic.config(), raw)


def test_same_size_corruption(raw: Path) -> None:
    path = raw / K562
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(SnapshotIntegrityError, match="SHA-256 differs"):
        verify_snapshot(synthetic.config(), raw)


def test_size_mismatch(raw: Path) -> None:
    with (raw / TARGET).open("ab") as handle:
        handle.write(b"0")
    with pytest.raises(SnapshotIntegrityError, match="bytes, manifest records"):
        verify_snapshot(synthetic.config(), raw)


def test_release_mismatch(raw: Path) -> None:
    config = synthetic.config().model_copy(update={"release": "other"})
    with pytest.raises(SnapshotIntegrityError, match="config is"):
        verify_snapshot(config, raw)


def test_pin_roundtrip_and_mismatch(raw: Path, tmp_path: Path) -> None:
    pin = pin_from_manifest(_manifest(raw), note="test pin")
    path = tmp_path / "pin.json"
    write_pin(path, pin)
    payload = json.loads(path.read_text())
    assert payload["schema"] == PIN_SCHEMA and payload["pin_kind"] == "retrospective"
    assert all(
        set(f) == {"path", "dataset", "bytes", "sha256"} for f in payload["files"]
    )
    assert "url" not in path.read_text() and str(raw) not in path.read_text()
    assert verify_snapshot(synthetic.config(), raw, path).pin == "retrospective"
    assert load_pin(path).fingerprint == pin.fingerprint

    # A consistent manifest that differs from the pin is rejected.
    other = pin.model_copy(update={"files": pin.files[1:]})
    with pytest.raises(SnapshotIntegrityError, match="differs from the pin"):
        verify_snapshot(synthetic.config(), raw, other)
    # A tampered pin file is rejected by its own fingerprint.
    payload["files"][0]["sha256"] = "0" * 64
    path.write_text(json.dumps(payload))
    with pytest.raises(SnapshotIntegrityError, match="fingerprint"):
        load_pin(path)


def test_build_rejects_before_clobbering(raw: Path, tmp_path: Path) -> None:
    out = tmp_path / "store.duckdb"
    build_store(synthetic.config(), raw, out)
    before = out.read_bytes()
    (raw / TARGET).with_name("part-00009.parquet").write_bytes(b"extra")
    with pytest.raises(SnapshotIntegrityError):
        build_store(synthetic.config(), raw, out)
    assert out.read_bytes() == before
    assert not out.with_name(out.name + ".tmp").exists()


def test_build_records_fingerprint(raw: Path, tmp_path: Path) -> None:
    expected = verify_snapshot(synthetic.config(), raw).fingerprint
    store = Store(build_store(synthetic.config(), raw, tmp_path / "s.duckdb"))
    try:
        assert store.meta["snapshot_fingerprint"] == expected
        assert store.snapshot["status"] == "verified"
        assert store.snapshot["pin"] == "none"
    finally:
        store.close()


def test_custom_fixture(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    config = SnapshotConfig(release="c1", base_url="https://x.invalid/", datasets=["a"])
    (raw / "opentargets/c1/a").mkdir(parents=True)
    (raw / "opentargets/c1/a/part-0.parquet").write_bytes(b"abc")
    synthetic.write_manifest_for(raw, config)
    assert verify_snapshot(config, raw).n_files == 1


def test_repo_pin_matches_local_manifest() -> None:
    """Read-only: the committed pin equals the local manifest, if present."""
    pin_path = REPO / "configs/snapshot-manifest.json"
    manifest_path = REPO / "data/raw" / MANIFEST_NAME
    if not pin_path.exists():
        pytest.skip("no committed pin")
    pin = load_pin(pin_path)
    config = load_snapshot_config(REPO / "configs/snapshot.yaml")
    assert (pin.source, pin.release) == (config.source, config.release)
    if not manifest_path.exists():
        pytest.skip("no local raw snapshot")
    manifest = Manifest.model_validate_json(manifest_path.read_text())
    assert manifest_fingerprint(manifest) == pin.fingerprint
