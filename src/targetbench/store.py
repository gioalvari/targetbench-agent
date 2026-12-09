"""Build and open the DuckDB store derived from the raw snapshot.

The store flattens the Open Targets parquet files into small tidy tables that
the MCP tools and the question generator share, so both read exactly the same
numbers. Tables:

``meta``
    ``key``/``value`` pairs: ``source``, ``release``, ``built_at``.
``targets``
    One row per Ensembl gene: ``id``, ``symbol``, ``name``, ``biotype``,
    ``chromosome`` and tractability flags (``tractable_sm``, ``tractable_ab``,
    ``tractable_pr``, ``tractable_oc``: any positive bucket for that modality;
    ``clinical_precedence``: approved drug or clinical candidate for any
    modality).
``target_aliases``
    ``target_id``, ``alias``, ``kind`` (``symbol``, ``synonym``, ``obsolete``)
    for symbol lookup.
``tractability``
    Positive tractability buckets: ``target_id``, ``modality``, ``category``.
``diseases``
    ``id``, ``name``, ``description``, ``is_therapeutic_area``, ``is_leaf``,
    ``therapeutic_area_ids``, ``therapeutic_area_names``.
``disease_aliases``
    ``disease_id``, ``alias`` (name and exact synonyms).
``assoc_overall``
    Direct overall associations: ``disease_id``, ``target_id``, ``score``,
    ``evidence_count``, ``novelty``.
``assoc_by_datatype``
    Direct associations per datatype: ``disease_id``, ``target_id``,
    ``datatype``, ``score``, ``evidence_count``.
``drugs``
    ``id``, ``name``, ``drug_type``, ``max_clinical_stage``, ``parent_id``.
``mechanisms``
    One row per (drug, target, mechanism): ``drug_id``, ``target_id``,
    ``mechanism_of_action``, ``action_type``, ``target_name``, ``target_type``.
``essentiality``
    One row per target in Open Targets ``target_essentiality`` (DepMap):
    ``target_id``, ``is_core_essential`` (Open Targets ``isEssential``),
    ``n_cell_lines``, ``n_tissues``, ``mean_gene_effect``, ``min_gene_effect``,
    ``frac_strong_dependency`` (share of cell lines with Chronos gene effect
    <= -1).
``essentiality_by_tissue``
    ``target_id``, ``tissue``, ``n_cell_lines``, ``mean_gene_effect``.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from targetbench.data.snapshot import SnapshotConfig, dataset_dir
from targetbench.logging import get_logger

logger = get_logger(__name__)

REQUIRED_DATASETS = (
    "target",
    "target_tractability",
    "disease",
    "association_overall_direct",
    "association_by_datatype_direct",
    "drug_mechanism_of_action",
    "drug_molecule",
    "target_essentiality",
)
CLINICAL_CATEGORIES = ("Approved Drug", "Advanced Clinical", "Phase 1 Clinical")
# Chronos gene effect at or below -1 is a strong dependency (the median effect
# of common essential genes is scaled to -1).
STRONG_EFFECT = -1.0
TABLES = (
    "targets",
    "target_aliases",
    "tractability",
    "diseases",
    "disease_aliases",
    "assoc_overall",
    "assoc_by_datatype",
    "drugs",
    "mechanisms",
    "essentiality",
    "essentiality_by_tissue",
)


def _glob(raw_root: Path, config: SnapshotConfig, dataset: str) -> str:
    """Return the parquet glob of one dataset, checking that files exist."""
    directory = dataset_dir(raw_root, config, dataset)
    if not any(directory.glob("*.parquet")):
        raise FileNotFoundError(
            f"No parquet files in {directory}; run `tbench fetch --dataset {dataset}`"
        )
    return (directory / "*.parquet").as_posix()


def _statements(src: dict[str, str]) -> list[str]:
    """Return the SQL building every table from the raw parquet globs."""
    clinical = ", ".join(f"'{c}'" for c in CLINICAL_CATEGORIES)
    return [
        f"""
        CREATE TABLE tractability AS
        SELECT targetId AS target_id, modality, category
        FROM read_parquet('{src["target_tractability"]}')
        WHERE value
        ORDER BY target_id, modality, category
        """,
        f"""
        CREATE TABLE targets AS
        WITH flags AS (
            SELECT
                target_id,
                bool_or(modality = 'SM') AS tractable_sm,
                bool_or(modality = 'AB') AS tractable_ab,
                bool_or(modality = 'PR') AS tractable_pr,
                bool_or(modality = 'OC') AS tractable_oc,
                bool_or(category IN ({clinical})) AS clinical_precedence
            FROM tractability
            GROUP BY target_id
        )
        SELECT
            t.id,
            t.approvedSymbol AS symbol,
            t.approvedName AS name,
            t.biotype,
            t.genomicLocation.chromosome AS chromosome,
            coalesce(f.tractable_sm, false) AS tractable_sm,
            coalesce(f.tractable_ab, false) AS tractable_ab,
            coalesce(f.tractable_pr, false) AS tractable_pr,
            coalesce(f.tractable_oc, false) AS tractable_oc,
            coalesce(f.clinical_precedence, false) AS clinical_precedence
        FROM read_parquet('{src["target"]}') AS t
        LEFT JOIN flags AS f ON f.target_id = t.id
        ORDER BY t.id
        """,
        f"""
        CREATE TABLE target_aliases AS
        SELECT DISTINCT target_id, alias, kind FROM (
            SELECT id AS target_id, approvedSymbol AS alias, 'symbol' AS kind
            FROM read_parquet('{src["target"]}')
            UNION ALL
            SELECT id, unnest(symbolSynonyms).label, 'synonym'
            FROM read_parquet('{src["target"]}')
            UNION ALL
            SELECT id, unnest(obsoleteSymbols).label, 'obsolete'
            FROM read_parquet('{src["target"]}')
        )
        WHERE alias IS NOT NULL AND alias <> ''
        ORDER BY target_id, kind, alias
        """,
        f"""
        CREATE TABLE diseases AS
        WITH raw AS (SELECT * FROM read_parquet('{src["disease"]}')),
        areas AS (
            SELECT r.id, list(ta.name ORDER BY ta.id) AS names
            FROM (SELECT id, unnest(therapeuticAreas) AS ta_id FROM raw) AS r
            JOIN raw AS ta ON ta.id = r.ta_id
            GROUP BY r.id
        )
        SELECT
            raw.id,
            raw.name,
            raw.description,
            coalesce(raw.ontology.isTherapeuticArea, false) AS is_therapeutic_area,
            coalesce(raw.ontology.leaf, false) AS is_leaf,
            list_sort(coalesce(raw.therapeuticAreas, []))
                AS therapeutic_area_ids,
            coalesce(areas.names, []) AS therapeutic_area_names
        FROM raw LEFT JOIN areas ON areas.id = raw.id
        ORDER BY raw.id
        """,
        f"""
        CREATE TABLE disease_aliases AS
        SELECT DISTINCT disease_id, alias FROM (
            SELECT id AS disease_id, name AS alias
            FROM read_parquet('{src["disease"]}')
            UNION ALL
            SELECT id, unnest(exactSynonyms)
            FROM read_parquet('{src["disease"]}')
        )
        WHERE alias IS NOT NULL AND alias <> ''
        ORDER BY disease_id, alias
        """,
        f"""
        CREATE TABLE assoc_overall AS
        SELECT
            diseaseId AS disease_id,
            targetId AS target_id,
            associationScore AS score,
            evidenceCount AS evidence_count,
            currentNovelty AS novelty
        FROM read_parquet('{src["association_overall_direct"]}')
        WHERE aggregationType = 'overall'
        ORDER BY disease_id, score DESC, target_id
        """,
        f"""
        CREATE TABLE assoc_by_datatype AS
        SELECT
            diseaseId AS disease_id,
            targetId AS target_id,
            aggregationValue AS datatype,
            associationScore AS score,
            evidenceCount AS evidence_count
        FROM read_parquet('{src["association_by_datatype_direct"]}')
        WHERE aggregationType = 'datatypeId'
        ORDER BY disease_id, datatype, score DESC, target_id
        """,
        f"""
        CREATE TABLE drugs AS
        SELECT
            id,
            name,
            drugType AS drug_type,
            maximumClinicalStage AS max_clinical_stage,
            parentId AS parent_id
        FROM read_parquet('{src["drug_molecule"]}')
        ORDER BY id
        """,
        f"""
        CREATE TABLE mechanisms AS
        WITH per_drug AS (
            SELECT unnest(chemblIds) AS drug_id, *
            FROM read_parquet('{src["drug_mechanism_of_action"]}')
        )
        SELECT DISTINCT
            drug_id,
            unnest(targets) AS target_id,
            mechanismOfAction AS mechanism_of_action,
            actionType AS action_type,
            targetName AS target_name,
            targetType AS target_type
        FROM per_drug
        ORDER BY target_id, drug_id, mechanism_of_action
        """,
        *_essentiality_sql(src["target_essentiality"]),
    ]


def _essentiality_sql(glob: str) -> list[str]:
    """Return the SQL summarising DepMap essentiality per target and tissue."""
    return [
        f"""
        CREATE TEMP TABLE _screens AS
        WITH tissues AS (
            SELECT targetId AS target_id, unnest(depMapEssentiality) AS t
            FROM read_parquet('{glob}')
        ),
        screens AS (
            SELECT target_id, t.tissueName AS tissue, unnest(t.screens) AS s
            FROM tissues
        )
        -- The same cell line can be listed more than once (one row per
        -- mutation annotation); keep one gene effect per target x cell line.
        SELECT
            target_id,
            s.depmapId AS depmap_id,
            min(tissue) AS tissue,
            avg(s.geneEffect) AS gene_effect
        FROM screens
        GROUP BY target_id, depmap_id
        """,
        f"""
        CREATE TABLE essentiality AS
        WITH stats AS (
            SELECT
                target_id,
                count(gene_effect) AS n_cell_lines,
                count(DISTINCT tissue) AS n_tissues,
                avg(gene_effect) AS mean_gene_effect,
                min(gene_effect) AS min_gene_effect,
                avg((gene_effect <= {STRONG_EFFECT})::INTEGER)
                    AS frac_strong_dependency
            FROM _screens
            GROUP BY target_id
        )
        SELECT
            e.targetId AS target_id,
            coalesce(e.isEssential, false) AS is_core_essential,
            coalesce(s.n_cell_lines, 0) AS n_cell_lines,
            coalesce(s.n_tissues, 0) AS n_tissues,
            s.mean_gene_effect,
            s.min_gene_effect,
            s.frac_strong_dependency
        FROM read_parquet('{glob}') AS e
        LEFT JOIN stats AS s ON s.target_id = e.targetId
        ORDER BY target_id
        """,
        """
        CREATE TABLE essentiality_by_tissue AS
        SELECT
            target_id,
            tissue,
            count(gene_effect) AS n_cell_lines,
            avg(gene_effect) AS mean_gene_effect
        FROM _screens
        GROUP BY target_id, tissue
        ORDER BY target_id, tissue
        """,
        "DROP TABLE _screens",
    ]


def build_store(config: SnapshotConfig, raw_root: Path, out: Path) -> Path:
    """Build the DuckDB store from downloaded parquet files.

    The database is written to a temporary file and renamed, so a failed
    build never leaves a half-written store behind.

    Parameters
    ----------
    config : SnapshotConfig
        Snapshot configuration (release and source).
    raw_root : Path
        Raw data directory containing ``<source>/<release>/<dataset>/``.
    out : Path
        DuckDB file to create (replaced if it exists).

    Returns
    -------
    Path
        ``out``.
    """
    src = {name: _glob(raw_root, config, name) for name in REQUIRED_DATASETS}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    try:
        con.execute("CREATE TABLE meta (key VARCHAR PRIMARY KEY, value VARCHAR)")
        con.executemany(
            "INSERT INTO meta VALUES (?, ?)",
            [
                ("source", config.source),
                ("release", config.release),
                ("built_at", datetime.now(UTC).isoformat(timespec="seconds")),
            ],
        )
        for sql in _statements(src):
            con.execute(sql)
        for table in TABLES:
            (count,) = _one(con, f"SELECT count(*) FROM {table}")
            logger.info("%s: %d rows", table, count)
    finally:
        con.close()
    tmp.replace(out)
    return out


def _one(
    con: duckdb.DuckDBPyConnection, sql: str, params: Any = None
) -> tuple[Any, ...]:
    """Fetch exactly one row."""
    row = con.execute(sql, params).fetchone()
    if row is None:
        raise LookupError(f"No row for: {sql}")
    return tuple(row)


class Store:
    """Read-only handle on a built DuckDB store.

    Parameters
    ----------
    path : Path
        DuckDB file produced by :func:`build_store`.

    Attributes
    ----------
    path : Path
        Database file.
    release : str
        Snapshot release identifier (from the ``meta`` table).
    source : str
        Data source name.
    """

    def __init__(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run `tbench build-store`")
        self.path = path
        self._con = duckdb.connect(str(path), read_only=True)
        meta = dict(self._con.execute("SELECT key, value FROM meta").fetchall())
        self.release: str = meta["release"]
        self.source: str = meta["source"]

    def rows(self, sql: str, params: Any = None) -> list[tuple[Any, ...]]:
        """Run a query and return all rows.

        Parameters
        ----------
        sql : str
            SQL with ``?`` placeholders.
        params : Any, optional
            Placeholder values.

        Returns
        -------
        list[tuple]
            Result rows.
        """
        cursor = self._con.cursor()
        try:
            return [tuple(r) for r in cursor.execute(sql, params).fetchall()]
        finally:
            cursor.close()

    def one(self, sql: str, params: Any = None) -> tuple[Any, ...] | None:
        """Run a query and return its first row, if any.

        Parameters
        ----------
        sql : str
            SQL with ``?`` placeholders.
        params : Any, optional
            Placeholder values.

        Returns
        -------
        tuple or None
            First row, or ``None`` when the result is empty.
        """
        result = self.rows(sql, params)
        return result[0] if result else None

    def close(self) -> None:
        """Close the connection."""
        self._con.close()
