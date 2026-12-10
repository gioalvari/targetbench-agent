"""Default filesystem locations.

Everything lives under one data directory (``./data`` by default, overridden
by the ``TBENCH_DATA_DIR`` environment variable) so that the snapshot, the
store and the generated questions move together.
"""

import os
from pathlib import Path

DATA_DIR_ENV = "TBENCH_DATA_DIR"
DEFAULT_SNAPSHOT_CONFIG = Path("configs/snapshot.yaml")
STORE_FILENAME = "targetbench.duckdb"


def data_dir() -> Path:
    """Return the root data directory.

    Returns
    -------
    Path
        ``$TBENCH_DATA_DIR`` if set, else ``./data``.
    """
    return Path(os.environ.get(DATA_DIR_ENV, "data"))


def raw_dir() -> Path:
    """Return the directory holding downloaded source files.

    Returns
    -------
    Path
        ``<data_dir>/raw``.
    """
    return data_dir() / "raw"


def default_rag_dir() -> Path:
    """Return the directory of the RAG cards and index.

    Returns
    -------
    Path
        ``<data_dir>/rag``.
    """
    return data_dir() / "rag"


def default_store_path() -> Path:
    """Return the default DuckDB store path.

    Returns
    -------
    Path
        ``<data_dir>/targetbench.duckdb``.
    """
    return data_dir() / STORE_FILENAME
