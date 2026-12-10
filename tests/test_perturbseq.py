"""Tests for the Perturb-seq reader and summaries."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from targetbench.data.perturbseq import (
    nearest_neighbors,
    parse_perturbation_id,
    perturbation_meta,
    read_bulk_h5ad,
    standardize_rows,
    summarise_screen,
    top_effects,
)
from tests import synthetic


@pytest.fixture(scope="module")
def screens(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("screens")
    synthetic.write_screens(directory)
    return directory


def test_parse_perturbation_id() -> None:
    assert parse_perturbation_id("104_ACTB_P1P2_ENSG00000075624") == (
        "ACTB",
        "P1P2",
        "ENSG00000075624",
    )
    assert parse_perturbation_id("10598_ZNF735_NM_001159524_ENSG00000223614") == (
        "ZNF735",
        "NM_001159524",
        "ENSG00000223614",
    )
    assert parse_perturbation_id("1_X_P1_nan") == ("X", "P1", None)


@pytest.mark.parametrize("name", ["k562.h5ad", "rpe1.h5ad"])
def test_reads_both_categorical_encodings(screens: Path, name: str) -> None:
    profiles = read_bulk_h5ad(screens / name)
    assert profiles.readout_ids[0] == synthetic.gene_id(1)
    assert profiles.readout_symbols[0] == "GENE1"
    assert profiles.x.dtype == np.float32
    assert profiles.x.shape == (len(profiles.obs), len(profiles.readout_ids))


def test_reads_plain_string_columns(tmp_path: Path) -> None:
    path = tmp_path / "plain.h5ad"
    text = h5py.string_dtype()
    with h5py.File(path, "w") as handle:
        handle.create_dataset("X", data=np.ones((1, 2), dtype=np.float32))
        obs = handle.create_group("obs")
        obs.attrs["_index"] = "idx"
        obs.attrs.create("column-order", ["label"], dtype=text)
        obs.create_dataset("idx", data=["1_A_P1_nan"], dtype=text)
        obs.create_dataset("label", data=["x"], dtype=text)
        var = handle.create_group("var")
        var.attrs["_index"] = "gene_id"
        var.create_dataset("gene_id", data=["E1", "E2"], dtype=text)
    profiles = read_bulk_h5ad(path)
    assert profiles.obs["label"].tolist() == ["x"]
    assert profiles.readout_symbols.tolist() == ["E1", "E2"]  # no gene_name


def test_meta_and_effects(screens: Path) -> None:
    profiles = read_bulk_h5ad(screens / "k562.h5ad")
    keep = np.isfinite(profiles.x).all(axis=0)
    assert not keep[synthetic.INF_COLUMN]
    meta = perturbation_meta(profiles, keep)
    assert "non-targeting" not in set(meta["gene_symbol"])
    primary = meta[meta["is_primary"]]
    assert sorted(primary["gene_symbol"]) == sorted(set(meta["gene_symbol"]))
    assert not meta.set_index("transcript").loc["P2", "is_primary"]
    effects = top_effects(profiles, meta, keep, n=3)
    assert len(effects) == 3 * len(meta)
    first = effects[effects["perturbation_id"] == meta["perturbation_id"][0]]
    assert first["rank"].tolist() == [1, 2, 3]
    assert np.all(np.diff(np.abs(first["z"].to_numpy())) <= 0)
    assert len(top_effects(profiles, meta, keep, n=100)) == keep.sum() * len(meta)


def test_neighbors_match_numpy_corrcoef(screens: Path) -> None:
    profiles = read_bulk_h5ad(screens / "k562.h5ad")
    keep = np.isfinite(profiles.x).all(axis=0)
    meta = perturbation_meta(profiles, keep)
    neighbors = nearest_neighbors(profiles, meta, keep, n=2, chunk=2)
    primary = meta[meta["is_primary"]].reset_index(drop=True)
    corr = np.corrcoef(profiles.x[primary["row"]][:, keep])
    np.fill_diagonal(corr, -np.inf)
    for i, pid in enumerate(primary["perturbation_id"]):
        got = neighbors[neighbors["perturbation_id"] == pid]
        expected = np.argsort(-corr[i])[:2]
        assert (
            got["neighbor_id"].tolist() == primary["perturbation_id"][expected].tolist()
        )
        assert got["pearson_r"].to_numpy() == pytest.approx(corr[i, expected], abs=1e-5)


def test_neighbors_need_two_profiles(screens: Path) -> None:
    profiles = read_bulk_h5ad(screens / "k562.h5ad")
    keep = np.isfinite(profiles.x).all(axis=0)
    meta = perturbation_meta(profiles, keep).head(1)
    assert nearest_neighbors(profiles, meta, keep).empty


def test_standardize_rows_flags_constant_rows() -> None:
    z, valid = standardize_rows(np.array([[1, 2, 3], [5, 5, 5]], dtype=np.float32))
    assert valid.tolist() == [True, False]
    assert float(z[0] @ z[0]) == pytest.approx(1.0)
    assert not z[1].any()


def test_summarise_screen_labels_cell_line(screens: Path) -> None:
    meta, effects, neighbors = summarise_screen(screens / "rpe1.h5ad", "RPE1")
    for frame in (meta, effects, neighbors):
        assert frame.columns[0] == "cell_line"
        assert set(frame["cell_line"]) == {"RPE1"}
    assert "row" not in meta
    assert meta["n_readouts"].tolist() == [4, 4]
