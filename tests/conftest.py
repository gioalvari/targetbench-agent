"""Shared fixtures: a synthetic snapshot and the store built from it."""

from pathlib import Path

import pytest

from targetbench.store import Store, build_store
from targetbench.tools import TargetBenchTools
from tests import synthetic


@pytest.fixture(scope="session")
def raw_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Raw directory holding the synthetic parquet snapshot."""
    root = tmp_path_factory.mktemp("raw")
    synthetic.write_raw(root)
    return root


@pytest.fixture(scope="session")
def store_path(raw_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """DuckDB store built from the synthetic snapshot."""
    out = tmp_path_factory.mktemp("store") / "targetbench.duckdb"
    return build_store(synthetic.config(), raw_root, out)


@pytest.fixture(scope="session")
def store(store_path: Path) -> Store:
    """Open read-only store."""
    return Store(store_path)


@pytest.fixture(scope="session")
def tools(store: Store) -> TargetBenchTools:
    """Tool instance over the synthetic store."""
    return TargetBenchTools(store)
