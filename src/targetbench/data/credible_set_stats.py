"""Derive per-credible-set GWAS statistics by column projection.

Open Targets 26.12 moved p-values and effect sizes out of ``credible_set``
into ``credible_set_variant`` (one row per variant of every GWAS and QTL
credible set; ~3.2 GB, above the snapshot size limit). Only four of its
columns are needed, so :func:`fetch_credible_set_stats` reads just those
column chunks with HTTP range requests (~10% of the bytes), keeps the
variants of GWAS credible sets and writes one row per credible set:

``credibleSetId``
    Open Targets credible set (study-locus) id.
``pValueMantissa``, ``pValueExponent``, ``negLog10P``
    Smallest marginal p-value among the set's variants (the most significant
    variant; ``negLog10P = -(log10(mantissa) + exponent)``).
``beta``
    ``reportedBeta`` of that variant (``NULL`` when not reported).
``nVariants``
    Variants in the credible set.

The output is ``<raw>/<source>/<release>/credible_set_stats/part-00000.parquet``,
recorded in the manifest with its SHA-256 and the upstream file sizes.
"""

import io
from pathlib import Path

import duckdb
import httpx
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from targetbench.data.snapshot import (
    Manifest,
    SnapshotConfig,
    _with_retries,
    dataset_dir,
    known_sha256,
    list_dataset,
    manifest_entry,
    record_file,
    remote_size,
    sha256_file,
)
from targetbench.logging import get_logger

logger = get_logger(__name__)

STATS_DATASET = "credible_set_stats"
UPSTREAM_DATASET = "credible_set_variant"
COLUMNS = ["credibleSetId", "pValueMantissa", "pValueExponent", "reportedBeta"]
OUTPUT_NAME = "part-00000.parquet"

# Best (most significant) variant per credible set; works on raw variant rows
# and on per-file partial results alike.
_REDUCE_SQL = """
SELECT
    credibleSetId,
    arg_max(pValueMantissa, negLog10P) AS pValueMantissa,
    arg_max(pValueExponent, negLog10P) AS pValueExponent,
    max(negLog10P) AS negLog10P,
    arg_max(beta, negLog10P) AS beta,
    sum(nVariants)::BIGINT AS nVariants
FROM rows
GROUP BY credibleSetId
ORDER BY credibleSetId
"""
_VARIANT_SQL = """
SELECT
    credibleSetId,
    pValueMantissa,
    pValueExponent,
    CASE WHEN pValueMantissa > 0
        THEN -(log10(pValueMantissa) + pValueExponent) END AS negLog10P,
    reportedBeta AS beta,
    1 AS nVariants
FROM variants
"""


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file using HTTP range requests.

    Parameters
    ----------
    client : httpx.Client
        HTTP client.
    url : str
        File URL (the server must honour ``Range`` headers).

    Attributes
    ----------
    size : int
        Remote file size.
    bytes_read : int
        Bytes transferred so far.
    """

    def __init__(self, client: httpx.Client, url: str) -> None:
        super().__init__()
        size = remote_size(client, url)
        if size is None:
            raise OSError(f"{url}: server did not report Content-Length")
        self._client = client
        self._url = url
        self._pos = 0
        self.size = size
        self.bytes_read = 0

    def readable(self) -> bool:
        """Return ``True``."""
        return True

    def seekable(self) -> bool:
        """Return ``True``."""
        return True

    def tell(self) -> int:
        """Return the current position."""
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        """Move the position (``SEEK_SET``, ``SEEK_CUR`` or ``SEEK_END``)."""
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self.size}
        self._pos = base[whence] + offset
        return self._pos

    def read(self, size: int = -1, /) -> bytes:
        """Read up to ``size`` bytes (all remaining bytes if negative)."""
        end = self.size if size < 0 else min(self._pos + size, self.size)
        if end <= self._pos:
            return b""
        headers = {"Range": f"bytes={self._pos}-{end - 1}"}

        def get() -> bytes:
            response = self._client.get(self._url, headers=headers)
            response.raise_for_status()
            if len(response.content) != end - self._pos:
                raise OSError(f"{self._url}: server ignored the Range header")
            return response.content

        data = _with_retries(get, f"GET {self._url} [{headers['Range']}]")
        self._pos += len(data)
        self.bytes_read += len(data)
        return data


def gwas_credible_set_ids(raw_root: Path, config: SnapshotConfig) -> pa.Array:
    """Return the ids of GWAS credible sets in the local ``credible_set``.

    Parameters
    ----------
    raw_root : Path
        Raw data directory.
    config : SnapshotConfig
        Snapshot configuration.

    Returns
    -------
    pyarrow.Array
        Credible set ids with ``studyType = 'gwas'``.

    Raises
    ------
    FileNotFoundError
        If ``credible_set`` has not been downloaded.
    """
    directory = dataset_dir(raw_root, config, "credible_set")
    if not any(directory.glob("*.parquet")):
        raise FileNotFoundError(
            f"No parquet files in {directory}; fetch credible_set first"
        )
    glob = (directory / "*.parquet").as_posix()
    with duckdb.connect() as con:
        table = con.execute(
            f"SELECT id FROM read_parquet('{glob}') WHERE studyType = 'gwas'"
        ).to_arrow_table()
    return table.column("id").combine_chunks()


def _reduce(
    con: duckdb.DuckDBPyConnection, table: pa.Table, name: str, sql: str
) -> pa.Table:
    """Run ``sql`` over ``table`` registered as view ``name``."""
    con.register(name, table)
    try:
        return con.execute(sql).to_arrow_table()
    finally:
        con.unregister(name)


def file_stats(
    client: httpx.Client, url: str, ids: pa.Array, con: duckdb.DuckDBPyConnection
) -> tuple[pa.Table, int, int]:
    """Best variant per GWAS credible set in one remote parquet file.

    Parameters
    ----------
    client : httpx.Client
        HTTP client.
    url : str
        ``credible_set_variant`` part URL.
    ids : pyarrow.Array
        GWAS credible set ids to keep.
    con : duckdb.DuckDBPyConnection
        Connection used for the aggregation.

    Returns
    -------
    tuple[pyarrow.Table, int, int]
        Partial statistics, upstream file size and bytes transferred.
    """
    remote = HttpRangeFile(client, url)
    parquet = pq.ParquetFile(remote)
    kept: list[pa.Table] = []
    for group in range(parquet.num_row_groups):
        table = parquet.read_row_group(group, columns=COLUMNS)
        mask = pc.is_in(table.column("credibleSetId"), value_set=ids)
        kept.append(table.filter(mask))
    if kept:
        variants = pa.concat_tables(kept)
    else:
        variants = parquet.schema_arrow.empty_table().select(COLUMNS)
    best = _reduce(con, variants, "variants", _VARIANT_SQL)
    partial = _reduce(con, best, "rows", _REDUCE_SQL)
    return partial, remote.size, remote.bytes_read


def fetch_credible_set_stats(
    client: httpx.Client,
    config: SnapshotConfig,
    raw_root: Path,
    manifest: Manifest,
    pinned: dict[str, str] | None = None,
) -> Path:
    """Build ``credible_set_stats`` from remote ``credible_set_variant`` parts.

    Skipped when the output exists with the digest recorded in the pin or the
    manifest. A cached file with another digest is derived again; a new
    derivation must reproduce the known digest, otherwise it is discarded and
    :class:`OSError` is raised (the recorded digest is never replaced).

    Parameters
    ----------
    client : httpx.Client
        HTTP client.
    config : SnapshotConfig
        Snapshot configuration (base URL and release).
    raw_root : Path
        Raw data directory; ``credible_set`` must be downloaded.
    manifest : Manifest
        Manifest updated in place.
    pinned : dict[str, str], optional
        Relative path -> SHA-256 from the snapshot pin.

    Returns
    -------
    Path
        The derived parquet file.

    Raises
    ------
    OSError
        If a new derivation differs from the known digest.
    """
    dest = dataset_dir(raw_root, config, STATS_DATASET) / OUTPUT_NAME
    rel = dest.relative_to(raw_root).as_posix()
    known = known_sha256(manifest, pinned or {}, rel)
    if dest.exists() and known is not None:
        if sha256_file(dest) == known:
            logger.info("skip %s (already derived, digest verified)", rel)
            return dest
        logger.warning("%s: SHA-256 differs from the known digest, deriving", rel)
    ids = gwas_credible_set_ids(raw_root, config)
    files = list_dataset(client, config, UPSTREAM_DATASET)
    logger.info(
        "%s: projecting %s from %d files for %d GWAS credible sets",
        STATS_DATASET,
        COLUMNS,
        len(files),
        len(ids),
    )
    partials: list[pa.Table] = []
    upstream: dict[str, int] = {}
    with duckdb.connect() as con:
        for remote in files:
            partial, size, transferred = file_stats(client, remote.url, ids, con)
            partials.append(partial)
            upstream[remote.url] = size
            logger.info(
                "%s: %d credible sets, %.1f of %.1f MB read",
                remote.name,
                partial.num_rows,
                transferred / 1e6,
                size / 1e6,
            )
        stats = _reduce(con, pa.concat_tables(partials), "rows", _REDUCE_SQL)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    pq.write_table(stats, tmp)
    if known is not None and sha256_file(tmp) != known:
        tmp.unlink()
        raise OSError(
            f"{rel}: new derivation differs from the known SHA-256 {known}; "
            "the library versions or the upstream files may have changed"
        )
    tmp.replace(dest)
    entry = manifest_entry(
        raw_root,
        dest,
        STATS_DATASET,
        files[0].url.rsplit("/", 1)[0] + "/",
        config.release,
    )
    entry.derived_from = upstream
    entry.note = (
        f"Column projection of {UPSTREAM_DATASET} ({', '.join(COLUMNS)}) "
        "restricted to GWAS credible sets; one row per set with the smallest "
        "p-value variant."
    )
    record_file(manifest, entry, known)
    logger.info("%s: %d rows -> %s", STATS_DATASET, stats.num_rows, dest)
    return dest
