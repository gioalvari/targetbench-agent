"""Tests for the figshare downloader (mocked API and file server)."""

import hashlib
from pathlib import Path

import httpx
import pytest

from targetbench.data import snapshot
from targetbench.data.figshare import md5_file
from targetbench.data.snapshot import (
    FigshareFile,
    FigshareSource,
    SnapshotConfig,
    fetch_snapshot,
)

BODY = {"a.h5ad": b"x" * 30, "b.txt": b"y" * 5}
SOURCE = FigshareSource(
    name="screens",
    article_id=7,
    version=2,
    licence="CC BY 4.0",
    citation="Someone 2022",
    files=[FigshareFile(name="a.h5ad", cell_line="K562")],
)


class FigshareServer:
    """Mock figshare API plus download host."""

    def __init__(self, md5: str | None = None) -> None:
        self.md5 = md5
        self.downloads = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.figshare.test":
            assert request.url.path == "/v2/articles/7/versions/2"
            files = [
                {
                    "name": name,
                    "size": len(body),
                    "download_url": f"https://dl.figshare.test/files/{name}",
                    "computed_md5": self.md5 or hashlib.md5(body).hexdigest(),
                }
                for name, body in BODY.items()
            ]
            return httpx.Response(200, json={"files": files})
        self.downloads += 1
        return httpx.Response(200, content=BODY[request.url.path.rsplit("/", 1)[-1]])


@pytest.fixture(autouse=True)
def _fake_api(monkeypatch: pytest.MonkeyPatch) -> None:
    from targetbench.data import figshare

    monkeypatch.setattr(
        figshare,
        "API_URL",
        "https://api.figshare.test/v2/articles/{article_id}/versions/{version}",
    )
    monkeypatch.setattr(snapshot, "RETRY_BACKOFF_S", 0.0)


def _config(source: FigshareSource = SOURCE) -> SnapshotConfig:
    return SnapshotConfig(
        release="t1", base_url="https://x.test/", datasets=["d"], figshare=[source]
    )


def test_downloads_and_records_figshare_file(tmp_path: Path) -> None:
    server = FigshareServer()
    with httpx.Client(transport=httpx.MockTransport(server)) as client:
        manifest = fetch_snapshot(
            _config(), tmp_path, datasets=["screens"], client=client
        )
        fetch_snapshot(_config(), tmp_path, datasets=["screens"], client=client)
    assert server.downloads == 1  # second run skipped
    dest = tmp_path / "figshare/7.v2/a.h5ad"
    assert dest.read_bytes() == BODY["a.h5ad"]
    entry = manifest.files["figshare/7.v2/a.h5ad"]
    assert entry.release == "figshare:7.v2"
    assert entry.dataset == "screens"
    assert entry.sha256 == hashlib.sha256(BODY["a.h5ad"]).hexdigest()
    assert md5_file(dest) == hashlib.md5(BODY["a.h5ad"]).hexdigest()


def test_md5_mismatch_raises(tmp_path: Path) -> None:
    server = FigshareServer(md5="0" * 32)
    with (
        httpx.Client(transport=httpx.MockTransport(server)) as client,
        pytest.raises(OSError, match="MD5"),
    ):
        fetch_snapshot(_config(), tmp_path, datasets=["screens"], client=client)
    assert not (tmp_path / "figshare/7.v2/a.h5ad").exists()


def test_missing_file_raises(tmp_path: Path) -> None:
    source = SOURCE.model_copy(update={"files": [FigshareFile(name="nope.h5ad")]})
    with (
        httpx.Client(transport=httpx.MockTransport(FigshareServer())) as client,
        pytest.raises(ValueError, match="nope.h5ad"),
    ):
        fetch_snapshot(_config(source), tmp_path, datasets=["screens"], client=client)


def test_config_names_include_every_kind() -> None:
    config = _config().model_copy(update={"derived": ["credible_set_stats"]})
    assert config.names() == ["d", "credible_set_stats", "screens"]
