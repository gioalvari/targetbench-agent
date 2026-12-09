"""Tests for the store builder and read-only handle."""

from pathlib import Path

import pytest

from targetbench.store import TABLES, Store, build_store
from tests import synthetic


def test_release_and_tables(store: Store) -> None:
    assert store.release == synthetic.RELEASE
    assert store.source == "opentargets"
    for table in TABLES:
        assert store.one(f"SELECT count(*) FROM {table}") is not None


def test_target_flags(store: Store) -> None:
    row = store.one(
        "SELECT symbol, tractable_sm, tractable_ab, clinical_precedence "
        "FROM targets WHERE id = ?",
        [synthetic.gene_id(1)],
    )
    # GENE1 has SM buckets; its AB bucket is false so it must not count.
    assert row == ("GENE1", True, False, True)


def test_disease_therapeutic_area_names(store: Store) -> None:
    row = store.one(
        "SELECT therapeutic_area_names, is_leaf FROM diseases WHERE id = ?",
        [synthetic.disease_id(2)],
    )
    assert row == (["synthetic area"], True)


def test_mechanisms_unnest_drugs_and_targets(store: Store) -> None:
    rows = store.rows("SELECT drug_id, target_id FROM mechanisms ORDER BY 1, 2")
    assert rows == [
        ("CHEMBL1", synthetic.gene_id(1)),
        ("CHEMBL2", synthetic.gene_id(1)),
        ("CHEMBL2", synthetic.gene_id(1)),
        ("CHEMBL2", synthetic.gene_id(2)),
    ]


def test_essentiality_deduplicates_cell_lines(store: Store) -> None:
    row = store.one(
        "SELECT n_cell_lines, n_tissues, min_gene_effect, frac_strong_dependency "
        "FROM essentiality WHERE target_id = ?",
        [synthetic.gene_id(1)],
    )
    assert row is not None
    assert row[:3] == (3, 2, pytest.approx(-1.5))
    assert row[3] == pytest.approx(2 / 3)


def test_only_matching_aggregation_types(store: Store) -> None:
    assert store.rows("SELECT DISTINCT datatype FROM assoc_by_datatype ORDER BY 1") == [
        ("genetic_association",),
        ("literature",),
    ]


def test_one_returns_none_when_empty(store: Store) -> None:
    assert store.one("SELECT * FROM targets WHERE id = 'nope'") is None


def test_missing_dataset_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="tbench fetch"):
        build_store(synthetic.config(), tmp_path, tmp_path / "x.duckdb")


def test_missing_store_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="build-store"):
        Store(tmp_path / "absent.duckdb")


def test_rebuild_replaces_store(raw_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "s.duckdb"
    build_store(synthetic.config(), raw_root, out)
    build_store(synthetic.config(), raw_root, out)
    db = Store(out)
    assert db.release == synthetic.RELEASE
    db.close()
    assert not out.with_name(out.name + ".tmp").exists()
