"""Build and open the DuckDB store derived from the raw snapshot.

The store flattens the Open Targets parquet files into small tidy tables that
the MCP tools and the question generator share, so both read exactly the same
numbers. Tables:

``meta``
    ``key``/``value`` pairs: ``source``, ``release``, ``built_at``, the
    per-source versions and the verified snapshot (``snapshot_fingerprint``,
    ``snapshot_n_files``, ``snapshot_bytes``, ``snapshot_pin``). Stores built
    before v1.0.1 lack the ``snapshot_*`` keys; :attr:`Store.snapshot` then
    reports them as unverified instead of inventing a fingerprint.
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
    ``target_id``, ``tissue``, ``n_cell_lines``, ``mean_gene_effect``,
    ``min_gene_effect``, ``frac_strong_dependency``.
``gwas_study``
    GWAS studies only (no QTL): ``study_id``, ``trait``, ``disease_ids``,
    ``pubmed_id``, ``first_author``, ``publication_date``, ``n_samples``,
    ``n_cases``, ``n_controls``, ``has_sumstats``, ``project_id``.
``gwas_study_disease``
    ``study_id``, ``disease_id`` (one row per mapped disease; not propagated
    through the ontology).
``gwas_credible_set``
    One row per GWAS credible set (study-locus): ``study_locus_id``,
    ``study_id``, ``lead_variant_id`` (``chr_pos_ref_alt``, GRCh38),
    ``chromosome``, ``position``, ``locus_start``, ``locus_end``,
    ``fine_mapping_method``, ``confidence``, ``p_value_mantissa``,
    ``p_value_exponent``, ``neg_log10_p``, ``beta`` (smallest-p variant of the
    set, from ``credible_set_stats``), ``n_variants``, ``top_target_id``,
    ``top_l2g_score`` (gene with the highest L2G score).
``gwas_l2g``
    Locus-to-gene scores of GWAS credible sets (>= 0.05 as published):
    ``study_locus_id``, ``target_id``, ``score``.
``perturb_meta``
    One row per targeting Perturb-seq perturbation (Replogle et al. 2022):
    ``cell_line``, ``perturbation_id``, ``target_id`` (Open Targets id, by
    Ensembl id then unique symbol), ``gene_symbol``, ``ensembl_id``,
    ``transcript``, ``n_cells``, ``knockdown_fold`` (target expression vs
    controls), ``baseline_expr``, ``on_target_z``, ``n_de_genes``,
    ``energy_test_p``, ``is_primary`` (one per gene and cell line),
    ``n_readouts``.
``perturb_effect``
    Top 50 readout genes per perturbation by ``|z|``: ``cell_line``,
    ``perturbation_id``, ``rank``, ``readout_id``, ``readout_symbol``,
    ``readout_target_id``, ``z``.
``perturb_neighbors``
    Top 20 primary perturbations by Pearson correlation of the profiles:
    ``cell_line``, ``perturbation_id``, ``rank``, ``neighbor_id``,
    ``pearson_r``.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from targetbench.data.integrity import snapshot_meta, verify_snapshot
from targetbench.data.perturbseq import summarise_screen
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
    "study",
    "credible_set",
    "l2g_prediction",
    "credible_set_stats",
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
    "gwas_study",
    "gwas_study_disease",
    "gwas_credible_set",
    "gwas_l2g",
    "perturb_meta",
    "perturb_effect",
    "perturb_neighbors",
)
# Raw Perturb-seq summaries, inserted from pandas before target mapping.
_PERTURB_STAGING = {
    "meta": """
        cell_line VARCHAR, perturbation_id VARCHAR, gene_symbol VARCHAR,
        ensembl_id VARCHAR, transcript VARCHAR, n_cells BIGINT,
        knockdown_fold DOUBLE, baseline_expr DOUBLE, on_target_z DOUBLE,
        n_de_genes BIGINT, energy_test_p DOUBLE, is_primary BOOLEAN,
        n_readouts BIGINT
    """,
    "effect": """
        cell_line VARCHAR, perturbation_id VARCHAR, rank INTEGER,
        readout_id VARCHAR, readout_symbol VARCHAR, z DOUBLE
    """,
    "neighbors": """
        cell_line VARCHAR, perturbation_id VARCHAR, rank INTEGER,
        neighbor_id VARCHAR, pearson_r DOUBLE
    """,
}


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
        *_gwas_sql(src),
    ]


def _gwas_sql(src: dict[str, str]) -> list[str]:
    """Return the SQL building the GWAS study, credible set and L2G tables."""
    return [
        f"""
        CREATE TABLE gwas_study AS
        SELECT
            studyId AS study_id,
            traitFromSource AS trait,
            list_sort(coalesce(diseaseIds, [])) AS disease_ids,
            pubmedId AS pubmed_id,
            publicationFirstAuthor AS first_author,
            publicationDate AS publication_date,
            nSamples AS n_samples,
            nCases AS n_cases,
            nControls AS n_controls,
            hasSumstats AS has_sumstats,
            projectId AS project_id
        FROM read_parquet('{src["study"]}')
        WHERE studyType = 'gwas'
        ORDER BY study_id
        """,
        """
        CREATE TABLE gwas_study_disease AS
        SELECT DISTINCT study_id, unnest(disease_ids) AS disease_id
        FROM gwas_study
        ORDER BY disease_id, study_id
        """,
        f"""
        CREATE TEMP TABLE _gwas_sets AS
        SELECT c.*
        FROM read_parquet('{src["credible_set"]}') AS c
        JOIN gwas_study AS s ON s.study_id = c.studyId
        WHERE c.studyType = 'gwas'
        """,
        f"""
        CREATE TABLE gwas_l2g AS
        SELECT l.credibleSetId AS study_locus_id, l.geneId AS target_id, l.score
        FROM read_parquet('{src["l2g_prediction"]}') AS l
        SEMI JOIN _gwas_sets AS c ON c.id = l.credibleSetId
        ORDER BY study_locus_id, score DESC, target_id
        """,
        f"""
        CREATE TABLE gwas_credible_set AS
        WITH top AS (
            SELECT study_locus_id, target_id, score
            FROM gwas_l2g
            QUALIFY row_number() OVER (
                PARTITION BY study_locus_id ORDER BY score DESC, target_id
            ) = 1
        )
        SELECT
            c.id AS study_locus_id,
            c.studyId AS study_id,
            c.leadVariantId AS lead_variant_id,
            c.chromosome,
            TRY_CAST(split_part(c.leadVariantId, '_', 2) AS BIGINT) AS position,
            c.locusStart AS locus_start,
            c.locusEnd AS locus_end,
            c.fineMappingMethod AS fine_mapping_method,
            c.confidence,
            s.pValueMantissa AS p_value_mantissa,
            s.pValueExponent AS p_value_exponent,
            s.negLog10P AS neg_log10_p,
            s.beta,
            s.nVariants AS n_variants,
            top.target_id AS top_target_id,
            top.score AS top_l2g_score
        FROM _gwas_sets AS c
        LEFT JOIN read_parquet('{src["credible_set_stats"]}') AS s
            ON s.credibleSetId = c.id
        LEFT JOIN top ON top.study_locus_id = c.id
        ORDER BY study_id, study_locus_id
        """,
        "DROP TABLE _gwas_sets",
    ]


def _perturb_sql() -> list[str]:
    """Return the SQL mapping staged Perturb-seq summaries to targets."""
    return [
        """
        CREATE TABLE perturb_meta AS
        WITH unique_symbol AS (
            SELECT symbol, min(id) AS id FROM targets
            GROUP BY symbol HAVING count(*) = 1
        )
        SELECT
            m.cell_line,
            m.perturbation_id,
            coalesce(t.id, u.id) AS target_id,
            m.* EXCLUDE (cell_line, perturbation_id)
        FROM _perturb_meta AS m
        LEFT JOIN targets AS t ON t.id = m.ensembl_id
        LEFT JOIN unique_symbol AS u ON u.symbol = m.gene_symbol
        ORDER BY cell_line, perturbation_id
        """,
        """
        CREATE TABLE perturb_effect AS
        SELECT e.* EXCLUDE (z), t.id AS readout_target_id, e.z
        FROM _perturb_effect AS e
        LEFT JOIN targets AS t ON t.id = e.readout_id
        ORDER BY cell_line, perturbation_id, rank
        """,
        """
        CREATE TABLE perturb_neighbors AS
        SELECT * FROM _perturb_neighbors
        ORDER BY cell_line, perturbation_id, rank
        """,
        "DROP TABLE _perturb_meta",
        "DROP TABLE _perturb_effect",
        "DROP TABLE _perturb_neighbors",
    ]


def _screens(config: SnapshotConfig, raw_root: Path) -> list[tuple[Path, str]]:
    """Return the Perturb-seq ``.h5ad`` files and cell lines of the config."""
    screens = []
    for source in config.figshare:
        for item in source.files:
            if item.cell_line is None:
                continue
            path = raw_root / source.directory / item.name
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} not found; run `tbench fetch --dataset {source.name}`"
                )
            screens.append((path, item.cell_line))
    return screens


def _load_perturbseq(
    con: duckdb.DuckDBPyConnection, screens: list[tuple[Path, str]]
) -> None:
    """Summarise every screen into staging tables, then map to targets."""
    for name, columns in _PERTURB_STAGING.items():
        con.execute(f"CREATE TEMP TABLE _perturb_{name} ({columns})")
    for path, cell_line in screens:
        frames = dict(
            zip(_PERTURB_STAGING, summarise_screen(path, cell_line), strict=True)
        )
        for name, frame in frames.items():
            con.register("_frame", pd.DataFrame(frame))
            con.execute(f"INSERT INTO _perturb_{name} BY NAME SELECT * FROM _frame")
            con.unregister("_frame")
    for sql in _perturb_sql():
        con.execute(sql)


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
        f"""
        CREATE TABLE essentiality_by_tissue AS
        SELECT
            target_id,
            tissue,
            count(gene_effect) AS n_cell_lines,
            avg(gene_effect) AS mean_gene_effect,
            min(gene_effect) AS min_gene_effect,
            avg((gene_effect <= {STRONG_EFFECT})::INTEGER)
                AS frac_strong_dependency
        FROM _screens
        GROUP BY target_id, tissue
        ORDER BY target_id, tissue
        """,
        "DROP TABLE _screens",
    ]


def source_versions(config: SnapshotConfig) -> dict[str, str]:
    """Describe the source and version behind each evidence family.

    Parameters
    ----------
    config : SnapshotConfig
        Snapshot configuration.

    Returns
    -------
    dict[str, str]
        ``gwas_source``, ``depmap_source`` and ``perturbseq_source`` strings
        stored in ``meta`` and repeated in tool outputs.
    """
    ot = f"Open Targets Platform {config.release}"
    perturb = "; ".join(s.citation for s in config.figshare) or "not loaded"
    return {
        "gwas_source": f"{ot} study, credible_set, l2g_prediction (CC0 1.0)",
        "depmap_source": (
            f"DepMap CRISPR (Chronos) via {ot} target_essentiality (CC0 1.0)"
        ),
        "perturbseq_source": perturb,
    }


def build_store(
    config: SnapshotConfig, raw_root: Path, out: Path, pin: Path | None = None
) -> Path:
    """Build the DuckDB store from downloaded parquet files.

    The raw snapshot is first verified against ``MANIFEST.json`` (and the pin
    when given) with :func:`~targetbench.data.integrity.verify_snapshot`:
    exact configured inventory and a streaming SHA-256 of every file. Any
    missing, extra or corrupt file raises before an existing store is
    touched. The database is then written to a temporary file and renamed,
    so a failed build never leaves a half-written store behind.

    Parameters
    ----------
    config : SnapshotConfig
        Snapshot configuration (release and source).
    raw_root : Path
        Raw data directory containing ``<source>/<release>/<dataset>/``.
    out : Path
        DuckDB file to create (replaced if it exists).
    pin : Path, optional
        Snapshot pin (``configs/snapshot-manifest.json``) to enforce.

    Returns
    -------
    Path
        ``out``.

    Raises
    ------
    targetbench.data.integrity.SnapshotIntegrityError
        The raw snapshot differs from its manifest or pin (missing files are
        also :class:`FileNotFoundError`).
    """
    verification = verify_snapshot(config, raw_root, pin)
    src = {name: _glob(raw_root, config, name) for name in REQUIRED_DATASETS}
    screens = _screens(config, raw_root)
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
                *source_versions(config).items(),
                *snapshot_meta(verification).items(),
            ],
        )
        for sql in _statements(src):
            con.execute(sql)
        _load_perturbseq(con, screens)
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


def store_snapshot(meta: dict[str, str]) -> dict[str, str | None]:
    """Describe the verified snapshot behind a store from its ``meta``.

    Parameters
    ----------
    meta : dict[str, str]
        ``meta`` table of a store.

    Returns
    -------
    dict[str, str or None]
        ``release``, ``fingerprint``, ``n_files``, ``pin``, ``status``; a store
        without ``snapshot_fingerprint`` (built before v1.0.1) is reported as
        ``unverified_legacy_store`` with ``None`` values, never a guess.
    """
    fingerprint = meta.get("snapshot_fingerprint")
    return {
        "release": meta.get("release"),
        "fingerprint": fingerprint,
        "n_files": meta.get("snapshot_n_files"),
        "pin": meta.get("snapshot_pin"),
        "status": "verified" if fingerprint else "unverified_legacy_store",
    }


def read_store_snapshot(path: Path) -> dict[str, str | None]:
    """Open a store read-only just to read :func:`store_snapshot`.

    Parameters
    ----------
    path : Path
        DuckDB store.

    Returns
    -------
    dict[str, str or None]
        Snapshot description.
    """
    con = duckdb.connect(str(path), read_only=True)
    try:
        meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
    finally:
        con.close()
    return store_snapshot(meta)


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
    meta : dict[str, str]
        Every ``meta`` key (release, build time, per-source versions).
    snapshot : dict[str, str or None]
        ``fingerprint``, ``n_files``, ``pin`` and ``status``
        (``verified`` or ``unverified_legacy_store`` for stores built before
        v1.0.1, whose fingerprint is ``None``).
    """

    def __init__(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run `tbench build-store`")
        self.path = path
        self._con = duckdb.connect(str(path), read_only=True)
        meta = dict(self._con.execute("SELECT key, value FROM meta").fetchall())
        self.meta: dict[str, str] = meta
        self.release: str = meta["release"]
        self.source: str = meta["source"]
        self.snapshot: dict[str, str | None] = store_snapshot(meta)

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
