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


def test_gwas_tables_keep_only_gwas(store: Store) -> None:
    assert store.rows("SELECT study_id FROM gwas_study ORDER BY 1") == [
        (synthetic.GWAS_STUDY,),
        (synthetic.GWAS_STUDY_2,),
        (synthetic.GWAS_STUDY_3,),
        (synthetic.GWAS_STUDY_4,),
    ]
    sets = store.rows("SELECT study_locus_id FROM gwas_credible_set ORDER BY 1")
    assert [s for (s,) in sets][:4] == ["cs01", "cs02", "cs03", "cs04"]
    assert "cs05" not in {s for (s,) in sets}
    assert store.one("SELECT count(*) FROM gwas_l2g WHERE study_locus_id = 'cs05'") == (
        0,
    )


def test_gwas_credible_set_columns(store: Store) -> None:
    row = store.one(
        "SELECT position, neg_log10_p, top_target_id, top_l2g_score "
        "FROM gwas_credible_set WHERE study_locus_id = 'cs02'"
    )
    assert row == (2000, pytest.approx(8.30103), synthetic.gene_id(5), 0.7)


def test_meta_records_source_versions(store: Store) -> None:
    assert store.meta["perturbseq_source"] == synthetic.FIGSHARE.citation
    assert "target_essentiality" in store.meta["depmap_source"]


def test_perturb_target_mapping(store: Store) -> None:
    row = store.one("SELECT target_id FROM perturb_meta WHERE gene_symbol = 'FAMOUS'")
    assert row == (synthetic.FAMOUS,)
    assert store.one(
        "SELECT count(*) FROM perturb_effect WHERE readout_target_id IS NULL"
    ) == (len(synthetic.K562_PERTURBATIONS) - 2,)  # NOTINOT, one per profile


def test_missing_screen_raises(raw_root: Path, tmp_path: Path) -> None:
    config = synthetic.config()
    config.figshare[0].files[0].name = "absent.h5ad"
    with pytest.raises(FileNotFoundError, match="tbench fetch --dataset screens"):
        build_store(config, raw_root, tmp_path / "x.duckdb")


def test_legacy_store_reports_unverified(tmp_path: Path) -> None:
    import duckdb

    from targetbench.store import read_store_snapshot

    path = tmp_path / "legacy.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE meta (key VARCHAR, value VARCHAR)")
    con.execute("INSERT INTO meta VALUES ('source', 'opentargets'), ('release', 'x')")
    con.close()
    snap = read_store_snapshot(path)
    assert snap["status"] == "unverified_legacy_store"
    assert snap["fingerprint"] is None and snap["release"] == "x"
