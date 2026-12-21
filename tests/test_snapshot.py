"""Tests for the snapshot fetcher (mocked HTTP) plus one network smoke test."""

import hashlib
import json
from pathlib import Path

import httpx
import pytest

from targetbench.data import snapshot
from targetbench.data.snapshot import (
    SnapshotConfig,
    SnapshotTooLargeError,
    fetch_snapshot,
    list_dataset,
    load_snapshot_config,
    parse_index,
    parse_size,
)

BASE = "https://mirror.test/release/output/"
PAYLOAD = {"part-00000.parquet": b"a" * 10, "part-00001.parquet": b"b" * 20}


def _index(sizes: dict[str, str]) -> str:
    rows = "".join(
        f'<tr><td valign="top"><img src="/icons/unknown.gif" alt="[   ]"></td>'
        f'<td><a href="{name}">{name}</a></td>'
        f'<td align="right">2026-11-17 16:33  </td><td align="right">{size}</td>'
        f"<td>&nbsp;</td></tr>\n"
        for name, size in sizes.items()
    )
    parent = (
        '<tr><td><a href="/pub/">Parent Directory</a></td><td>&nbsp;</td>'
        '<td align="right">  - </td></tr>\n'
    )
    return f"<html><table>{parent}{rows}</table></html>"


def _config(max_bytes: int = 1_000_000) -> SnapshotConfig:
    return SnapshotConfig(
        release="t1", base_url=BASE, datasets=["alpha"], max_dataset_bytes=max_bytes
    )


class Server:
    """Mock HTTP server counting requests and injecting failures."""

    def __init__(
        self, sizes: dict[str, str] | None = None, fail_first: int = 0
    ) -> None:
        default = {"part-00000.parquet": "10", "part-00001.parquet": "20"}
        self.sizes = default if sizes is None else sizes
        self.fail_first = fail_first
        self.gets: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.fail_first:
            self.fail_first -= 1
            raise httpx.ConnectError("refused", request=request)
        path = request.url.path
        if path.endswith("/alpha/"):
            return httpx.Response(200, text=_index(self.sizes))
        name = path.rsplit("/", 1)[-1]
        if name not in PAYLOAD:
            return httpx.Response(404)
        body = PAYLOAD[name]
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": str(len(body))})
        self.gets.append(name)
        return httpx.Response(200, content=body)


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(snapshot, "RETRY_BACKOFF_S", 0.0)


def test_parse_size() -> None:
    assert parse_size("4.6M") == int(4.6 * 1024**2)
    assert parse_size(" 423K ") == 423 * 1024
    assert parse_size("1.2G") == int(1.2 * 1024**3)
    assert parse_size("512") == 512
    assert parse_size("-") == 0
    assert parse_size("") == 0


def test_parse_index_skips_parent_and_dirs() -> None:
    html = _index({"part-00001.parquet": "2M", "part-00000.parquet": "1K"})
    assert parse_index(html) == [
        ("part-00000.parquet", 1024),
        ("part-00001.parquet", 2 * 1024**2),
    ]


def test_list_dataset_retries(tmp_path: Path) -> None:
    server = Server(fail_first=1)
    with httpx.Client(transport=httpx.MockTransport(server)) as client:
        files = list_dataset(client, _config(), "alpha")
    assert [f.url for f in files] == [
        f"{BASE}alpha/part-00000.parquet",
        f"{BASE}alpha/part-00001.parquet",
    ]


def test_list_dataset_empty_raises() -> None:
    server = Server(sizes={})
    with (
        httpx.Client(transport=httpx.MockTransport(server)) as client,
        pytest.raises(ValueError, match="No parquet"),
    ):
        list_dataset(client, _config(), "alpha")


def test_fetch_writes_manifest_and_skips_existing(tmp_path: Path) -> None:
    server = Server()
    with httpx.Client(transport=httpx.MockTransport(server)) as client:
        manifest = fetch_snapshot(_config(), tmp_path, client=client)
        assert sorted(server.gets) == sorted(PAYLOAD)
        fetch_snapshot(_config(), tmp_path, client=client)
    assert len(server.gets) == 2  # second run skipped both files
    on_disk = json.loads((tmp_path / "MANIFEST.json").read_text())
    entry = on_disk["files"]["opentargets/t1/alpha/part-00001.parquet"]
    assert entry["bytes"] == 20
    assert entry["sha256"] == hashlib.sha256(b"b" * 20).hexdigest()
    assert entry["release"] == "t1"
    assert entry["url"] == f"{BASE}alpha/part-00001.parquet"
    assert manifest.release == "t1"


def test_fetch_redownloads_wrong_size(tmp_path: Path) -> None:
    dest = tmp_path / "opentargets/t1/alpha/part-00000.parquet"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"short")
    server = Server()
    with httpx.Client(transport=httpx.MockTransport(server)) as client:
        fetch_snapshot(_config(), tmp_path, client=client)
    assert dest.read_bytes() == PAYLOAD["part-00000.parquet"]


ALPHA0 = "opentargets/t1/alpha/part-00000.parquet"


def test_fetch_refetches_same_size_corruption(tmp_path: Path) -> None:
    server = Server()
    with httpx.Client(transport=httpx.MockTransport(server)) as client:
        fetch_snapshot(_config(), tmp_path, client=client)
        known = json.loads((tmp_path / "MANIFEST.json").read_text())["files"][ALPHA0]
        dest = tmp_path / ALPHA0
        dest.write_bytes(b"z" * 10)  # same size, different bytes
        fetch_snapshot(_config(), tmp_path, client=client)
    assert dest.read_bytes() == PAYLOAD["part-00000.parquet"]
    assert server.gets.count("part-00000.parquet") == 2
    after = json.loads((tmp_path / "MANIFEST.json").read_text())["files"][ALPHA0]
    assert after == known  # digest and fetch time kept


def test_fetch_never_replaces_known_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = Server()
    with httpx.Client(transport=httpx.MockTransport(server)) as client:
        fetch_snapshot(_config(), tmp_path, client=client)
        known = json.loads((tmp_path / "MANIFEST.json").read_text())["files"][ALPHA0]
        (tmp_path / ALPHA0).write_bytes(b"z" * 10)
        # The mirror now serves other bytes of the same size.
        monkeypatch.setitem(PAYLOAD, "part-00000.parquet", b"y" * 10)
        with pytest.raises(OSError, match="SHA-256 differs"):
            fetch_snapshot(_config(), tmp_path, client=client)
    after = json.loads((tmp_path / "MANIFEST.json").read_text())["files"][ALPHA0]
    assert after["sha256"] == known["sha256"]
    assert not (tmp_path / (ALPHA0 + ".part")).exists()


def test_fetch_enforces_pin(tmp_path: Path) -> None:
    from targetbench.data.integrity import (
        PinnedFile,
        SnapshotPin,
        snapshot_fingerprint,
        write_pin,
    )

    files = {ALPHA0: (10, "0" * 64)}
    pin = SnapshotPin(
        source="opentargets",
        release="t1",
        pin_kind="retrospective",
        note="test",
        fingerprint=snapshot_fingerprint("opentargets", "t1", files),
        files=[PinnedFile(path=ALPHA0, dataset="alpha", bytes=10, sha256="0" * 64)],
    )
    write_pin(tmp_path / "pin.json", pin)
    raw = tmp_path / "raw"
    with (
        httpx.Client(transport=httpx.MockTransport(Server())) as client,
        pytest.raises(OSError, match="SHA-256 differs"),
    ):
        fetch_snapshot(_config(), raw, client=client, pin=tmp_path / "pin.json")
    assert not (raw / ALPHA0).exists()


def test_fetch_refuses_large_dataset(tmp_path: Path) -> None:
    server = Server(sizes={"part-00000.parquet": "2G"})
    with (
        httpx.Client(transport=httpx.MockTransport(server)) as client,
        pytest.raises(SnapshotTooLargeError),
    ):
        fetch_snapshot(_config(), tmp_path, client=client)
    assert server.gets == []


def test_fetch_rejects_unknown_dataset(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not in the snapshot config"):
        fetch_snapshot(_config(), tmp_path, datasets=["beta"])


def test_client_errors_are_not_retried(tmp_path: Path) -> None:
    server = Server(sizes={"missing.parquet": "1"})
    with (
        httpx.Client(transport=httpx.MockTransport(server)) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        fetch_snapshot(_config(), tmp_path, client=client)


def test_transport_errors_give_up(tmp_path: Path) -> None:
    server = Server(fail_first=100)
    with (
        httpx.Client(transport=httpx.MockTransport(server)) as client,
        pytest.raises(httpx.ConnectError),
    ):
        list_dataset(client, _config(), "alpha")


def test_repo_config_loads() -> None:
    config = load_snapshot_config(Path("configs/snapshot.yaml"))
    assert config.release == "26.12"
    assert config.base_url.endswith("/26.12/output/")
    assert "association_by_datatype_direct" in config.datasets


@pytest.mark.network
def test_real_index_listing() -> None:
    config = load_snapshot_config(Path("configs/snapshot.yaml"))
    with httpx.Client(timeout=snapshot.TIMEOUT, follow_redirects=True) as client:
        files = list_dataset(client, config, "disease")
    assert files
    assert all(f.name.endswith(".parquet") for f in files)
