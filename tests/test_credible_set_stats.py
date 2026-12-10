"""Tests for the column-projected ``credible_set_stats`` derivation."""

import io
import math
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from targetbench.data import snapshot
from targetbench.data.credible_set_stats import (
    OUTPUT_NAME,
    STATS_DATASET,
    HttpRangeFile,
    gwas_credible_set_ids,
)
from targetbench.data.snapshot import SnapshotConfig, fetch_snapshot
from tests.test_snapshot import _index

BASE = "https://mirror.test/release/output/"


def _parquet(rows: list[dict[str, object]]) -> bytes:
    sink = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), sink, row_group_size=2)
    return sink.getvalue()


def _variant(cs: str, m: float, e: int, beta: float | None) -> dict[str, object]:
    return {
        "credibleSetId": cs,
        "variantId": "1_1_A_G",
        "pValueMantissa": m,
        "pValueExponent": e,
        "reportedBeta": beta,
        "posteriorProbability": 0.5,
    }


PARTS = {
    "part-00000.parquet": _parquet(
        [
            _variant("a", 1.0, -5, 0.1),
            _variant("q", 1.0, -50, 9.0),  # QTL credible set: dropped
            _variant("a", 3.0, -8, -0.2),
        ]
    ),
    "part-00001.parquet": _parquet(
        [_variant("a", 5.0, -9, 0.3), _variant("b", 0.0, 0, None)]
    ),
}


class RangeServer:
    """Mock mirror serving an index page and parquet parts with ranges."""

    def __init__(self, ignore_range: bool = False) -> None:
        self.ignore_range = ignore_range
        self.gets = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/credible_set_variant/"):
            sizes = {name: str(len(body)) for name, body in PARTS.items()}
            return httpx.Response(200, text=_index(sizes))
        body = PARTS[path.rsplit("/", 1)[-1]]
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": str(len(body))})
        self.gets += 1
        start, end = request.headers["range"].removeprefix("bytes=").split("-")
        if self.ignore_range:
            return httpx.Response(200, content=body)
        return httpx.Response(206, content=body[int(start) : int(end) + 1])


def _setup(tmp_path: Path) -> SnapshotConfig:
    config = SnapshotConfig(
        release="t1",
        base_url=BASE,
        datasets=["credible_set"],
        derived=["credible_set_stats"],
    )
    directory = tmp_path / "opentargets/t1/credible_set"
    directory.mkdir(parents=True)
    rows = [
        {"id": "a", "studyType": "gwas"},
        {"id": "b", "studyType": "gwas"},
        {"id": "q", "studyType": "eqtl"},
    ]
    pq.write_table(pa.Table.from_pylist(rows), directory / "part-00000.parquet")
    return config


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(snapshot, "RETRY_BACKOFF_S", 0.0)


def test_derives_best_variant_per_gwas_set(tmp_path: Path) -> None:
    config = _setup(tmp_path)
    server = RangeServer()
    with httpx.Client(transport=httpx.MockTransport(server)) as client:
        manifest = fetch_snapshot(
            config, tmp_path, datasets=[STATS_DATASET], client=client
        )
        out = tmp_path / "opentargets/t1" / STATS_DATASET / OUTPUT_NAME
        rows = {r["credibleSetId"]: r for r in pq.read_table(out).to_pylist()}
        assert set(rows) == {"a", "b"}
        best = rows["a"]
        # 5e-9 in the second file beats 3e-8 and 1e-5 in the first.
        assert (best["pValueMantissa"], best["pValueExponent"]) == (5.0, -9)
        assert best["negLog10P"] == pytest.approx(-math.log10(5e-9))
        assert (best["beta"], best["nVariants"]) == (0.3, 3)
        assert rows["b"]["negLog10P"] is None
        entry = manifest.files[out.relative_to(tmp_path).as_posix()]
        assert entry.dataset == STATS_DATASET
        assert entry.url == f"{BASE}credible_set_variant/"
        assert entry.derived_from == {
            f"{BASE}credible_set_variant/{n}": len(b) for n, b in PARTS.items()
        }
        assert entry.note is not None and "projection" in entry.note
        gets = server.gets
        fetch_snapshot(config, tmp_path, datasets=[STATS_DATASET], client=client)
    assert server.gets == gets  # second run skipped


def test_range_must_be_honoured(tmp_path: Path) -> None:
    server = RangeServer(ignore_range=True)
    url = f"{BASE}credible_set_variant/part-00000.parquet"
    with httpx.Client(transport=httpx.MockTransport(server)) as client:
        remote = HttpRangeFile(client, url)
        assert remote.readable() and remote.seekable()
        assert remote.seek(-4, io.SEEK_END) == remote.size - 4
        with pytest.raises(OSError, match="Range"):
            remote.read(2)
        assert remote.seek(remote.size) == remote.size
        assert remote.read() == b""


def test_range_file_needs_content_length() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200)

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(OSError, match="Content-Length"),
    ):
        HttpRangeFile(client, "https://x.test/f.parquet")


def test_needs_local_credible_set(tmp_path: Path) -> None:
    config = SnapshotConfig(release="t1", base_url=BASE, datasets=["credible_set"])
    with pytest.raises(FileNotFoundError, match="credible_set"):
        gwas_credible_set_ids(tmp_path, config)
