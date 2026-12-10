"""Read Replogle et al. 2022 pseudo-bulk Perturb-seq profiles and summarise them.

The figshare ``*_normalized_bulk_01.h5ad`` files are AnnData objects written
by an old ``anndata`` (categoricals stored as integer codes with an HDF5
object reference to their categories), read here with ``h5py`` only:

``X``
    perturbations x readout genes, float32, mean expression per perturbation
    z-normalised against non-targeting control cells (gem-group wise).
``obs``
    One row per perturbation, index ``gene_transcript`` formatted
    ``<id>_<gene>_<transcript>_<ensembl>`` (``non-targeting`` controls have
    ``non-targeting`` in every field; a few Ensembl ids are ``nan``), plus QC
    columns such as ``num_cells_filtered``, ``fold_expr`` (target expression
    relative to controls), ``control_expr`` and ``anderson_darling_counts``
    (number of differentially expressed genes).
``var``
    One row per readout gene, index ``gene_id`` (Ensembl), ``gene_name``.

A few readout genes hold ``+inf`` for some perturbations (zero control
variance); those columns are dropped before any summary.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt
import pandas as pd

from targetbench.logging import get_logger

logger = get_logger(__name__)

NON_TARGETING = "non-targeting"
N_EFFECTS = 50
N_NEIGHBORS = 20
CHUNK_ROWS = 1024

FloatArray = npt.NDArray[np.float32]


@dataclass
class BulkProfiles:
    """Pseudo-bulk profiles of one Perturb-seq screen.

    Attributes
    ----------
    obs : pandas.DataFrame
        One row per perturbation; index is the perturbation id.
    readout_ids, readout_symbols : numpy.ndarray
        Ensembl id and symbol of each readout gene (columns of ``x``).
    x : numpy.ndarray
        perturbations x readout genes z-scores (float32).
    """

    obs: pd.DataFrame
    readout_ids: npt.NDArray[np.object_]
    readout_symbols: npt.NDArray[np.object_]
    x: FloatArray


def _strings(values: Any) -> npt.NDArray[np.object_]:
    """Decode an array of bytes or str to an object array of str."""
    return np.array(
        [v.decode() if isinstance(v, bytes) else str(v) for v in values], dtype=object
    )


def _decode(codes: Any, categories: npt.NDArray[np.object_]) -> npt.NDArray[Any]:
    """Map categorical codes to values (code -1 is missing)."""
    index: npt.NDArray[np.int64] = np.asarray(codes, dtype=np.int64)
    values: npt.NDArray[Any] = categories[np.maximum(index, 0)]
    values[index < 0] = None
    return values


def _column(handle: h5py.File, group: h5py.Group, name: str) -> npt.NDArray[Any]:
    """Read one AnnData dataframe column, decoding categoricals."""
    node = group[name]
    if isinstance(node, h5py.Group):  # anndata >= 0.8 categorical
        return _decode(node["codes"][:], _strings(node["categories"][:]))
    if "categories" in node.attrs:  # anndata < 0.8 categorical
        return _decode(node[:], _strings(handle[node.attrs["categories"]][:]))
    values = node[:]
    if values.dtype.kind in ("O", "S", "U"):
        return _strings(values)
    return np.asarray(values)


def _frame(handle: h5py.File, key: str) -> pd.DataFrame:
    """Read an AnnData dataframe group (``obs`` or ``var``)."""
    group = handle[key]
    index_name = group.attrs["_index"]
    columns = [str(c) for c in group.attrs.get("column-order", [])]
    data = {c: _column(handle, group, c) for c in columns}
    index = _strings(group[index_name][:])
    return pd.DataFrame(data, index=pd.Index(index, name=str(index_name)))


def read_bulk_h5ad(path: Path) -> BulkProfiles:
    """Read a pseudo-bulk ``.h5ad`` file with ``h5py``.

    Parameters
    ----------
    path : Path
        ``*_normalized_bulk_01.h5ad`` file.

    Returns
    -------
    BulkProfiles
        Observations, readout genes and the dense z-score matrix.
    """
    with h5py.File(path, "r") as handle:
        obs = _frame(handle, "obs")
        var = _frame(handle, "var")
        x = np.asarray(handle["X"][:], dtype=np.float32)
    symbols = var["gene_name"].to_numpy(dtype=object) if "gene_name" in var else None
    ids = var.index.to_numpy(dtype=object)
    return BulkProfiles(
        obs=obs,
        readout_ids=ids,
        readout_symbols=symbols if symbols is not None else ids.copy(),
        x=x,
    )


def parse_perturbation_id(perturbation_id: str) -> tuple[str, str, str | None]:
    """Split ``<id>_<gene>_<transcript>_<ensembl>`` into its parts.

    Parameters
    ----------
    perturbation_id : str
        ``obs`` index value, e.g. ``104_ACTB_P1P2_ENSG00000075624``.

    Returns
    -------
    tuple[str, str, str or None]
        Gene symbol, transcript tag (``P1``, ``P1P2``, ``NM_...``) and Ensembl
        id (``None`` when missing).
    """
    parts = perturbation_id.split("_")
    gene, ensembl = parts[1], parts[-1]
    transcript = "_".join(parts[2:-1])
    return gene, transcript, ensembl if ensembl.startswith("ENSG") else None


def _obs_float(obs: pd.DataFrame, name: str) -> npt.NDArray[np.float64]:
    """Return an ``obs`` column as float64 (NaN when absent)."""
    if name not in obs:
        return np.full(len(obs), np.nan)
    return obs[name].to_numpy(dtype=np.float64)


def perturbation_meta(profiles: BulkProfiles, keep: npt.NDArray[np.bool_]) -> Any:
    """Describe every targeting perturbation.

    Parameters
    ----------
    profiles : BulkProfiles
        Screen profiles.
    keep : numpy.ndarray
        Readout columns kept (finite in every row).

    Returns
    -------
    pandas.DataFrame
        ``perturbation_id``, ``gene_symbol``, ``ensembl_id``, ``transcript``,
        ``n_cells``, ``knockdown_fold``, ``baseline_expr``, ``on_target_z``,
        ``n_de_genes``, ``energy_test_p``, ``is_primary`` and the row index
        ``row`` into ``profiles.x``.
    """
    obs = profiles.obs
    parsed = [parse_perturbation_id(p) for p in obs.index]
    column = {
        gid: j for j, gid in enumerate(profiles.readout_ids) if keep[j]
    }  # readout Ensembl id -> column
    on_target = [
        float(profiles.x[i, column[e]]) if e is not None and e in column else np.nan
        for i, (_, _, e) in enumerate(parsed)
    ]
    meta = pd.DataFrame(
        {
            "row": np.arange(len(obs)),
            "perturbation_id": obs.index.to_numpy(dtype=object),
            "gene_symbol": [g for g, _, _ in parsed],
            "ensembl_id": [e for _, _, e in parsed],
            "transcript": [t for _, t, _ in parsed],
            "n_cells": _obs_float(obs, "num_cells_filtered"),
            "knockdown_fold": _obs_float(obs, "fold_expr"),
            "baseline_expr": _obs_float(obs, "control_expr"),
            "on_target_z": on_target,
            "n_de_genes": _obs_float(obs, "anderson_darling_counts"),
            "energy_test_p": _obs_float(obs, "energy_test_p_value"),
        }
    )
    meta = meta[meta["gene_symbol"] != NON_TARGETING].copy()
    # One primary perturbation per gene: strongest knockdown of the target,
    # then most cells, then id (alternative transcripts are kept as
    # secondary rows).
    ranked = meta.assign(
        _kd=meta["knockdown_fold"].fillna(np.inf), _cells=-meta["n_cells"].fillna(0)
    ).sort_values(["gene_symbol", "_kd", "_cells", "perturbation_id"])
    primary = ranked.drop_duplicates("gene_symbol")["perturbation_id"]
    meta["is_primary"] = meta["perturbation_id"].isin(set(primary))
    meta["n_cells"] = meta["n_cells"].round().astype("Int64")
    meta["n_de_genes"] = meta["n_de_genes"].round().astype("Int64")
    return meta.reset_index(drop=True)


def top_effects(
    profiles: BulkProfiles,
    meta: pd.DataFrame,
    keep: npt.NDArray[np.bool_],
    n: int = N_EFFECTS,
) -> pd.DataFrame:
    """Return the ``n`` readout genes with the largest ``|z|`` per perturbation.

    Parameters
    ----------
    profiles : BulkProfiles
        Screen profiles.
    meta : pandas.DataFrame
        Output of :func:`perturbation_meta`.
    keep : numpy.ndarray
        Readout columns kept.
    n : int, default 50
        Readout genes per perturbation.

    Returns
    -------
    pandas.DataFrame
        ``perturbation_id``, ``rank`` (1 = largest ``|z|``), ``readout_id``,
        ``readout_symbol``, ``z`` (signed).
    """
    x = profiles.x[meta["row"].to_numpy()][:, keep]
    ids = profiles.readout_ids[keep]
    symbols = profiles.readout_symbols[keep]
    n = min(n, x.shape[1])
    magnitude = np.abs(x)
    top = np.argpartition(-magnitude, n - 1, axis=1)[:, :n]
    order = np.argsort(
        -np.take_along_axis(magnitude, top, axis=1), axis=1, kind="stable"
    )
    top = np.take_along_axis(top, order, axis=1)
    rows = np.repeat(np.arange(len(meta)), n)
    cols = top.ravel()
    return pd.DataFrame(
        {
            "perturbation_id": meta["perturbation_id"].to_numpy()[rows],
            "rank": np.tile(np.arange(1, n + 1), len(meta)),
            "readout_id": ids[cols],
            "readout_symbol": symbols[cols],
            "z": x[rows, cols].astype(np.float64),
        }
    )


def standardize_rows(x: FloatArray) -> tuple[FloatArray, npt.NDArray[np.bool_]]:
    """Centre and scale rows so that ``z @ z.T`` gives Pearson correlations.

    Parameters
    ----------
    x : numpy.ndarray
        Profiles (rows) over readout genes (columns).

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Standardised rows divided by ``sqrt(n_columns)`` and a mask of rows
        with non-zero variance.
    """
    centred = x.astype(np.float64) - x.mean(axis=1, keepdims=True, dtype=np.float64)
    norm = np.sqrt((centred**2).sum(axis=1, keepdims=True))
    valid = norm[:, 0] > 0
    z = np.divide(centred, norm, out=np.zeros_like(centred), where=norm > 0)
    return z.astype(np.float32), valid


def nearest_neighbors(
    profiles: BulkProfiles,
    meta: pd.DataFrame,
    keep: npt.NDArray[np.bool_],
    n: int = N_NEIGHBORS,
    chunk: int = CHUNK_ROWS,
) -> pd.DataFrame:
    """Return the ``n`` most correlated primary perturbations of each one.

    Pearson correlation of the profiles over the kept readout genes, computed
    as blocks of ``z @ z.T`` on row-standardised profiles.

    Parameters
    ----------
    profiles : BulkProfiles
        Screen profiles.
    meta : pandas.DataFrame
        Output of :func:`perturbation_meta`.
    keep : numpy.ndarray
        Readout columns kept.
    n : int, default 20
        Neighbours per perturbation.
    chunk : int, default 1024
        Rows per correlation block.

    Returns
    -------
    pandas.DataFrame
        ``perturbation_id``, ``rank`` (1 = most correlated),
        ``neighbor_id``, ``pearson_r``.
    """
    primary = meta[meta["is_primary"]]
    z, valid = standardize_rows(profiles.x[primary["row"].to_numpy()][:, keep])
    ids = primary["perturbation_id"].to_numpy()[valid]
    z = z[valid]
    n = min(n, len(ids) - 1)
    frames: list[pd.DataFrame] = []
    if n < 1:
        return pd.DataFrame(
            columns=["perturbation_id", "rank", "neighbor_id", "pearson_r"]
        )
    for start in range(0, len(ids), chunk):
        block = z[start : start + chunk] @ z.T
        own = np.arange(block.shape[0])
        block[own, own + start] = -np.inf
        top = np.argpartition(-block, n - 1, axis=1)[:, :n]
        values = np.take_along_axis(block, top, axis=1)
        order = np.argsort(-values, axis=1, kind="stable")
        top = np.take_along_axis(top, order, axis=1)
        values = np.take_along_axis(values, order, axis=1)
        frames.append(
            pd.DataFrame(
                {
                    "perturbation_id": np.repeat(ids[start : start + chunk], n),
                    "rank": np.tile(np.arange(1, n + 1), block.shape[0]),
                    "neighbor_id": ids[top.ravel()],
                    "pearson_r": values.ravel().astype(np.float64),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def summarise_screen(
    path: Path, cell_line: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Derive metadata, top effects and neighbours of one screen.

    Parameters
    ----------
    path : Path
        Pseudo-bulk ``.h5ad`` file.
    cell_line : str
        Cell line label stored in every row (e.g. ``K562``).

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame, pandas.DataFrame]
        Perturbation metadata, top effects and neighbours, each with a
        leading ``cell_line`` column.
    """
    profiles = read_bulk_h5ad(path)
    keep: npt.NDArray[np.bool_] = np.asarray(np.isfinite(profiles.x).all(axis=0))
    logger.info(
        "%s: %d perturbations x %d readouts (%d readouts with non-finite "
        "values dropped)",
        cell_line,
        profiles.x.shape[0],
        profiles.x.shape[1],
        int((~keep).sum()),
    )
    meta = perturbation_meta(profiles, keep)
    effects = top_effects(profiles, meta, keep)
    neighbors = nearest_neighbors(profiles, meta, keep)
    meta = meta.drop(columns="row").assign(n_readouts=int(keep.sum()))
    tables = []
    for frame in (meta, effects, neighbors):
        frame.insert(0, "cell_line", cell_line)
        tables.append(frame)
    return tables[0], tables[1], tables[2]
