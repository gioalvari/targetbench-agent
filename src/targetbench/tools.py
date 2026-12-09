"""Typed, read-only drug-target-discovery tools over the DuckDB store.

Every tool is a plain method of :class:`TargetBenchTools` returning a pydantic
model that carries the snapshot ``release``, so the same functions serve the
MCP server (:mod:`targetbench.mcp_server`) and in-process evaluation.
Outputs are bounded: list-returning tools accept at most :data:`MAX_K` items.
"""

import re
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, Field

from targetbench.store import Store

MAX_K = 50
SCORE_DECIMALS = 4
TOP_TISSUES = 5
ENSEMBL_RE = re.compile(r"^ENSG\d{11}$", re.IGNORECASE)

# Order in which drugs are listed: most advanced clinical stage first.
CLINICAL_STAGE_ORDER = (
    "APPROVAL",
    "PREAPPROVAL",
    "PHASE_3",
    "PHASE_2_3",
    "PHASE_2",
    "PHASE_1_2",
    "PHASE_1",
    "EARLY_PHASE_1",
    "IND",
    "PRECLINICAL",
    "UNKNOWN",
)

K = Annotated[int, Field(ge=1, le=MAX_K, description=f"Number of items (1-{MAX_K}).")]


class NotFoundError(ValueError):
    """Raised when an identifier, symbol or name cannot be resolved."""


class ToolResult(BaseModel):
    """Base of every tool output.

    Attributes
    ----------
    release : str
        Snapshot release the answer was computed from.
    """

    release: str


class TargetHit(BaseModel):
    """A target matching a search.

    Attributes
    ----------
    id : str
        Ensembl gene id.
    symbol : str
        Approved symbol.
    name : str
        Approved name.
    biotype : str
        Ensembl biotype.
    match : str
        How the query matched (``id``, ``symbol``, ``alias``, ``symbol_prefix``,
        ``name``).
    """

    id: str
    symbol: str
    name: str | None
    biotype: str | None
    match: str


class TargetSearch(ToolResult):
    """Result of :meth:`TargetBenchTools.search_target`.

    Attributes
    ----------
    query : str
        Query as given.
    hits : list[TargetHit]
        Best matches first.
    """

    query: str
    hits: list[TargetHit]


class DiseaseHit(BaseModel):
    """A disease or phenotype matching a search.

    Attributes
    ----------
    id : str
        Ontology id (EFO, MONDO, HP, ...), e.g. ``MONDO_0005148``.
    name : str
        Preferred name.
    therapeutic_areas : list[str]
        Names of the therapeutic areas it belongs to.
    match : str
        How the query matched (``id``, ``name``, ``synonym``, ``name_prefix``,
        ``name_contains``, ``synonym_contains``).
    """

    id: str
    name: str
    therapeutic_areas: list[str]
    match: str


class DiseaseSearch(ToolResult):
    """Result of :meth:`TargetBenchTools.search_disease`.

    Attributes
    ----------
    query : str
        Query as given.
    hits : list[DiseaseHit]
        Best matches first.
    """

    query: str
    hits: list[DiseaseHit]


class Tractability(BaseModel):
    """Open Targets tractability summary.

    Attributes
    ----------
    small_molecule, antibody, protac, other_modalities : bool
        At least one positive bucket for the modality (SM, AB, PR, OC).
    clinical_precedence : bool
        Approved drug or clinical candidate in any modality.
    buckets : dict[str, list[str]]
        Positive buckets per modality code.
    """

    small_molecule: bool
    antibody: bool
    protac: bool
    other_modalities: bool
    clinical_precedence: bool
    buckets: dict[str, list[str]]


class TargetDetails(ToolResult):
    """Result of :meth:`TargetBenchTools.get_target`.

    Attributes
    ----------
    id, symbol, name, biotype, chromosome : str
        Gene annotation.
    tractability : Tractability
        Tractability summary.
    n_associated_diseases : int
        Diseases with a direct overall association.
    n_known_drugs : int
        Distinct drugs with a curated mechanism on this target.
    is_core_essential : bool or None
        DepMap core essential flag (``None`` when not screened).
    """

    id: str
    symbol: str
    name: str | None
    biotype: str | None
    chromosome: str | None
    tractability: Tractability
    n_associated_diseases: int
    n_known_drugs: int
    is_core_essential: bool | None


class AssociatedTarget(BaseModel):
    """One row of a disease's target ranking.

    Attributes
    ----------
    rank : int
        1-based rank by score (ties broken by target id).
    target_id, symbol : str
        Target identity.
    score : float
        Direct association score in [0, 1], rounded to 4 decimals.
    evidence_count : int
        Number of evidence strings behind the score.
    """

    rank: int
    target_id: str
    symbol: str
    score: float
    evidence_count: int | None


class TopAssociatedTargets(ToolResult):
    """Result of :meth:`TargetBenchTools.top_associated_targets`.

    Attributes
    ----------
    disease_id, disease_name : str
        Disease identity.
    datatype : str or None
        Evidence datatype, or ``None`` for the overall score.
    n_associated : int
        Total targets with a direct association (before truncation to ``k``).
    targets : list[AssociatedTarget]
        Highest scores first.
    """

    disease_id: str
    disease_name: str
    datatype: str | None
    n_associated: int
    targets: list[AssociatedTarget]


class AssociationScore(ToolResult):
    """Result of :meth:`TargetBenchTools.association_score`.

    Attributes
    ----------
    target_id, symbol, disease_id, disease_name : str
        Pair identity.
    datatype : str or None
        Evidence datatype, or ``None`` for the overall score.
    score : float or None
        Direct association score (``None``: no direct association).
    evidence_count : int or None
        Evidence count behind the score.
    rank : int or None
        Rank of the target among the disease's targets for this score.
    n_associated : int
        Targets with a direct association to the disease for this score.
    """

    target_id: str
    symbol: str
    disease_id: str
    disease_name: str
    datatype: str | None
    score: float | None
    evidence_count: int | None
    rank: int | None
    n_associated: int


class KnownDrug(BaseModel):
    """A drug acting on a target.

    Attributes
    ----------
    drug_id : str
        ChEMBL id.
    name : str
        Preferred name.
    drug_type : str
        Modality (small molecule, antibody, ...).
    max_clinical_stage : str
        Most advanced clinical stage across indications.
    action_types : list[str]
        Action types on this target (INHIBITOR, AGONIST, ...).
    mechanisms : list[str]
        Mechanism-of-action descriptions.
    """

    drug_id: str
    name: str | None
    drug_type: str | None
    max_clinical_stage: str | None
    action_types: list[str]
    mechanisms: list[str]


class KnownDrugs(ToolResult):
    """Result of :meth:`TargetBenchTools.known_drugs_for_target`.

    Attributes
    ----------
    target_id, symbol : str
        Target identity.
    n_drugs : int
        Total distinct drugs (before truncation to ``k``).
    drugs : list[KnownDrug]
        Most advanced clinical stage first.
    """

    target_id: str
    symbol: str
    n_drugs: int
    drugs: list[KnownDrug]


class TissueEffect(BaseModel):
    """Mean DepMap gene effect in one tissue.

    Attributes
    ----------
    tissue : str
        Tissue name.
    n_cell_lines : int
        Cell lines screened.
    mean_gene_effect : float
        Mean Chronos gene effect (more negative: stronger dependency).
    """

    tissue: str
    n_cell_lines: int
    mean_gene_effect: float | None


class Essentiality(ToolResult):
    """Result of :meth:`TargetBenchTools.essentiality`.

    Attributes
    ----------
    target_id, symbol : str
        Target identity.
    screened : bool
        Whether the target is in the DepMap data.
    is_core_essential : bool or None
        Open Targets / DepMap core essential flag.
    n_cell_lines, n_tissues : int
        Screen coverage.
    mean_gene_effect, min_gene_effect : float or None
        Chronos gene effect summary across cell lines.
    frac_strong_dependency : float or None
        Share of cell lines with gene effect <= -1.
    most_dependent_tissues : list[TissueEffect]
        Tissues with the most negative mean gene effect.
    """

    target_id: str
    symbol: str
    screened: bool
    is_core_essential: bool | None
    n_cell_lines: int
    n_tissues: int
    mean_gene_effect: float | None
    min_gene_effect: float | None
    frac_strong_dependency: float | None
    most_dependent_tissues: list[TissueEffect]


def _round(value: Any) -> float | None:
    """Round a score for output (``None`` passes through)."""
    return None if value is None else round(float(value), SCORE_DECIMALS)


def _check_k(k: int) -> int:
    """Validate a result-size argument."""
    if not 1 <= k <= MAX_K:
        raise ValueError(f"k must be between 1 and {MAX_K}, got {k}")
    return k


class TargetBenchTools:
    """Read-only tools over one store.

    Parameters
    ----------
    store : Store or Path
        Open store, or path to a DuckDB file built by ``tbench build-store``.
    """

    def __init__(self, store: Store | Path) -> None:
        self.store = store if isinstance(store, Store) else Store(store)
        self.release = self.store.release
        self._datatypes: list[str] | None = None

    # -- resolution -----------------------------------------------------

    def datatypes(self) -> list[str]:
        """Return the evidence datatypes present in the store.

        Returns
        -------
        list[str]
            Sorted datatype ids, e.g. ``genetic_association``.
        """
        if self._datatypes is None:
            self._datatypes = [
                r[0]
                for r in self.store.rows(
                    "SELECT DISTINCT datatype FROM assoc_by_datatype ORDER BY 1"
                )
            ]
        return self._datatypes

    def _check_datatype(self, datatype: str | None) -> str | None:
        """Validate a datatype argument (``None`` means overall)."""
        if datatype is None or datatype in ("", "overall"):
            return None
        if datatype not in self.datatypes():
            raise ValueError(
                f"Unknown datatype {datatype!r}; valid: {', '.join(self.datatypes())}"
            )
        return datatype

    def resolve_target(self, target: str) -> tuple[str, str]:
        """Resolve an Ensembl id or symbol to ``(id, approved symbol)``.

        Approved symbols win over synonyms. When a symbol is shared (e.g.
        pseudo-autosomal genes) protein-coding genes off chromosome Y win.

        Parameters
        ----------
        target : str
            Ensembl gene id, approved symbol, or an unambiguous alias.

        Returns
        -------
        tuple[str, str]
            Ensembl id and approved symbol.

        Raises
        ------
        NotFoundError
            If nothing or more than one gene matches an alias.
        """
        query = target.strip()
        if ENSEMBL_RE.match(query):
            row = self.store.one(
                "SELECT id, symbol FROM targets WHERE id = ?", [query.upper()]
            )
            if row is None:
                raise NotFoundError(f"No target with id {query!r}")
            return row[0], row[1]
        row = self.store.one(
            """
            SELECT id, symbol FROM targets WHERE upper(symbol) = upper(?)
            ORDER BY biotype = 'protein_coding' DESC, chromosome = 'Y', id
            LIMIT 1
            """,
            [query],
        )
        if row is not None:
            return row[0], row[1]
        matches = self.store.rows(
            """
            SELECT DISTINCT t.id, t.symbol FROM target_aliases AS a
            JOIN targets AS t ON t.id = a.target_id
            WHERE upper(a.alias) = upper(?) ORDER BY t.id
            """,
            [query],
        )
        if len(matches) == 1:
            return matches[0][0], matches[0][1]
        if matches:
            options = ", ".join(f"{s} ({i})" for i, s in matches[:10])
            raise NotFoundError(f"{query!r} is ambiguous: {options}")
        raise NotFoundError(f"No target matches {query!r}; try search_target")

    def resolve_disease(self, disease: str) -> tuple[str, str]:
        """Resolve a disease id, name or unambiguous synonym.

        Parameters
        ----------
        disease : str
            Ontology id (``MONDO_0005148`` or ``MONDO:0005148``), exact name,
            or an exact synonym matching a single disease.

        Returns
        -------
        tuple[str, str]
            Disease id and name.

        Raises
        ------
        NotFoundError
            If nothing matches or a synonym is ambiguous.
        """
        query = disease.strip()
        row = self.store.one(
            "SELECT id, name FROM diseases WHERE upper(id) = upper(?)",
            [query.replace(":", "_")],
        )
        if row is None:
            row = self.store.one(
                "SELECT id, name FROM diseases WHERE lower(name) = lower(?) "
                "ORDER BY id LIMIT 1",
                [query],
            )
        if row is not None:
            return row[0], row[1]
        matches = self.store.rows(
            """
            SELECT DISTINCT d.id, d.name FROM disease_aliases AS a
            JOIN diseases AS d ON d.id = a.disease_id
            WHERE lower(a.alias) = lower(?) ORDER BY d.id
            """,
            [query],
        )
        if len(matches) == 1:
            return matches[0][0], matches[0][1]
        if matches:
            options = ", ".join(f"{n} ({i})" for i, n in matches[:10])
            raise NotFoundError(f"{query!r} is ambiguous: {options}")
        raise NotFoundError(f"No disease matches {query!r}; try search_disease")

    # -- tools ----------------------------------------------------------

    def search_target(self, query: str, k: K = 10) -> TargetSearch:
        """Find targets (genes) by Ensembl id, symbol, alias or name.

        Parameters
        ----------
        query : str
            Free text, e.g. ``PCSK9``, ``ENSG00000169174`` or ``proprotein``.
        k : int, default 10
            Maximum hits (1-50).

        Returns
        -------
        TargetSearch
            Exact id/symbol matches first, then aliases, symbol prefixes and
            name substrings; protein-coding genes first within a tier.
        """
        _check_k(k)
        q = query.strip()
        rows = self.store.rows(
            """
            WITH c AS (
                SELECT id AS target_id, 0 AS tier, 'id' AS how
                FROM targets WHERE upper(id) = upper($q)
                UNION ALL
                SELECT id, 1, 'symbol' FROM targets WHERE upper(symbol) = upper($q)
                UNION ALL
                SELECT target_id, 2, 'alias' FROM target_aliases
                WHERE kind <> 'symbol' AND upper(alias) = upper($q)
                UNION ALL
                SELECT id, 3, 'symbol_prefix' FROM targets
                WHERE starts_with(upper(symbol), upper($q))
                UNION ALL
                SELECT id, 4, 'name' FROM targets
                WHERE contains(lower(name), lower($q))
            ),
            best AS (
                SELECT target_id, min(tier) AS tier, arg_min(how, tier) AS how
                FROM c GROUP BY target_id
            )
            SELECT t.id, t.symbol, t.name, t.biotype, best.how
            FROM best JOIN targets AS t ON t.id = best.target_id
            ORDER BY best.tier, t.biotype = 'protein_coding' DESC,
                     length(t.symbol), t.symbol, t.id
            LIMIT $k
            """,
            {"q": q, "k": k},
        )
        hits = [
            TargetHit(id=r[0], symbol=r[1], name=r[2], biotype=r[3], match=r[4])
            for r in rows
        ]
        return TargetSearch(release=self.release, query=query, hits=hits)

    def search_disease(self, query: str, k: K = 10) -> DiseaseSearch:
        """Find diseases or phenotypes by ontology id, name or synonym.

        Parameters
        ----------
        query : str
            Free text, e.g. ``type 2 diabetes`` or ``MONDO_0005148``.
        k : int, default 10
            Maximum hits (1-50).

        Returns
        -------
        DiseaseSearch
            Exact id/name matches first, then synonyms, name prefixes and
            substrings; shorter names first within a tier.
        """
        _check_k(k)
        q = query.strip()
        rows = self.store.rows(
            """
            WITH c AS (
                SELECT id AS disease_id, 0 AS tier, 'id' AS how FROM diseases
                WHERE upper(id) = upper(replace($q, ':', '_'))
                UNION ALL
                SELECT id, 1, 'name' FROM diseases WHERE lower(name) = lower($q)
                UNION ALL
                SELECT disease_id, 2, 'synonym' FROM disease_aliases
                WHERE lower(alias) = lower($q)
                UNION ALL
                SELECT id, 3, 'name_prefix' FROM diseases
                WHERE starts_with(lower(name), lower($q))
                UNION ALL
                SELECT id, 4, 'name_contains' FROM diseases
                WHERE contains(lower(name), lower($q))
                UNION ALL
                SELECT disease_id, 5, 'synonym_contains' FROM disease_aliases
                WHERE contains(lower(alias), lower($q))
            ),
            best AS (
                SELECT disease_id, min(tier) AS tier, arg_min(how, tier) AS how
                FROM c GROUP BY disease_id
            )
            SELECT d.id, d.name, d.therapeutic_area_names, best.how
            FROM best JOIN diseases AS d ON d.id = best.disease_id
            ORDER BY best.tier, length(d.name), d.name, d.id
            LIMIT $k
            """,
            {"q": q, "k": k},
        )
        hits = [
            DiseaseHit(id=r[0], name=r[1], therapeutic_areas=list(r[2]), match=r[3])
            for r in rows
        ]
        return DiseaseSearch(release=self.release, query=query, hits=hits)

    def get_target(self, target_id_or_symbol: str) -> TargetDetails:
        """Describe a target: annotation, tractability, associations, drugs.

        Parameters
        ----------
        target_id_or_symbol : str
            Ensembl gene id or symbol.

        Returns
        -------
        TargetDetails
            Target annotation and summary counts.
        """
        target_id, _ = self.resolve_target(target_id_or_symbol)
        row = self.store.one(
            """
            SELECT t.id, t.symbol, t.name, t.biotype, t.chromosome,
                   t.tractable_sm, t.tractable_ab, t.tractable_pr, t.tractable_oc,
                   t.clinical_precedence,
                   (SELECT count(*) FROM assoc_overall WHERE target_id = t.id),
                   (SELECT count(DISTINCT drug_id) FROM mechanisms
                    WHERE target_id = t.id),
                   (SELECT any_value(is_core_essential) FROM essentiality
                    WHERE target_id = t.id)
            FROM targets AS t WHERE t.id = ?
            """,
            [target_id],
        )
        assert row is not None  # resolve_target guarantees existence
        buckets: dict[str, list[str]] = {}
        for modality, category in self.store.rows(
            "SELECT modality, category FROM tractability WHERE target_id = ? "
            "ORDER BY modality, category",
            [target_id],
        ):
            buckets.setdefault(modality, []).append(category)
        return TargetDetails(
            release=self.release,
            id=row[0],
            symbol=row[1],
            name=row[2],
            biotype=row[3],
            chromosome=row[4],
            tractability=Tractability(
                small_molecule=row[5],
                antibody=row[6],
                protac=row[7],
                other_modalities=row[8],
                clinical_precedence=row[9],
                buckets=buckets,
            ),
            n_associated_diseases=row[10],
            n_known_drugs=row[11],
            is_core_essential=row[12],
        )

    def _ranking_source(self, datatype: str | None) -> tuple[str, list[Any]]:
        """Return the FROM clause and params selecting one score family."""
        if datatype is None:
            return "assoc_overall WHERE disease_id = ?", []
        return "assoc_by_datatype WHERE disease_id = ? AND datatype = ?", [datatype]

    def top_associated_targets(
        self, disease_id: str, datatype: str | None = None, k: K = 10
    ) -> TopAssociatedTargets:
        """Rank the targets directly associated with a disease.

        Parameters
        ----------
        disease_id : str
            Disease id (or exact name).
        datatype : str, optional
            Evidence datatype (``genetic_association``, ``somatic_mutation``,
            ``known_drug``, ``affected_pathway``, ``rna_expression``,
            ``animal_model``, ``literature``, ``genetic_literature``);
            overall score if omitted.
        k : int, default 10
            Targets to return (1-50).

        Returns
        -------
        TopAssociatedTargets
            Highest direct association scores first.
        """
        _check_k(k)
        dtype = self._check_datatype(datatype)
        did, name = self.resolve_disease(disease_id)
        source, extra = self._ranking_source(dtype)
        (total,) = self.store.one(f"SELECT count(*) FROM {source}", [did, *extra]) or (
            0,
        )
        rows = self.store.rows(
            f"""
            SELECT s.target_id, t.symbol, s.score, s.evidence_count
            FROM (SELECT * FROM {source}) AS s
            JOIN targets AS t ON t.id = s.target_id
            ORDER BY s.score DESC, s.target_id
            LIMIT ?
            """,
            [did, *extra, k],
        )
        targets = [
            AssociatedTarget(
                rank=i,
                target_id=r[0],
                symbol=r[1],
                score=_round(r[2]) or 0.0,
                evidence_count=r[3],
            )
            for i, r in enumerate(rows, start=1)
        ]
        return TopAssociatedTargets(
            release=self.release,
            disease_id=did,
            disease_name=name,
            datatype=dtype,
            n_associated=total,
            targets=targets,
        )

    def association_score(
        self, target: str, disease: str, datatype: str | None = None
    ) -> AssociationScore:
        """Return the direct association score of one target-disease pair.

        Parameters
        ----------
        target : str
            Ensembl gene id or symbol.
        disease : str
            Disease id or exact name.
        datatype : str, optional
            Evidence datatype; overall score if omitted.

        Returns
        -------
        AssociationScore
            Score, evidence count and rank (``score`` is ``None`` when the
            pair has no direct association).
        """
        dtype = self._check_datatype(datatype)
        tid, symbol = self.resolve_target(target)
        did, name = self.resolve_disease(disease)
        source, extra = self._ranking_source(dtype)
        row = self.store.one(
            f"""
            WITH ranked AS (
                SELECT target_id, score, evidence_count,
                       row_number() OVER (ORDER BY score DESC, target_id) AS rank,
                       count(*) OVER () AS n
                FROM {source}
            )
            SELECT score, evidence_count, rank, n FROM ranked WHERE target_id = ?
            """,
            [did, *extra, tid],
        )
        if row is None:
            (total,) = self.store.one(
                f"SELECT count(*) FROM {source}", [did, *extra]
            ) or (0,)
            score, evidence, rank = None, None, None
        else:
            score, evidence, rank, total = _round(row[0]), row[1], row[2], row[3]
        return AssociationScore(
            release=self.release,
            target_id=tid,
            symbol=symbol,
            disease_id=did,
            disease_name=name,
            datatype=dtype,
            score=score,
            evidence_count=evidence,
            rank=rank,
            n_associated=total,
        )

    def known_drugs_for_target(self, target: str, k: K = 20) -> KnownDrugs:
        """List drugs with a curated mechanism of action on a target.

        Parameters
        ----------
        target : str
            Ensembl gene id or symbol.
        k : int, default 20
            Drugs to return (1-50).

        Returns
        -------
        KnownDrugs
            Most advanced clinical stage first, then by name.
        """
        _check_k(k)
        tid, symbol = self.resolve_target(target)
        stage_case = " ".join(
            f"WHEN '{stage}' THEN {i}" for i, stage in enumerate(CLINICAL_STAGE_ORDER)
        )
        rows = self.store.rows(
            f"""
            SELECT m.drug_id, d.name, d.drug_type, d.max_clinical_stage,
                   list_sort(list(DISTINCT m.action_type)
                       FILTER (WHERE m.action_type IS NOT NULL)),
                   list_sort(list(DISTINCT m.mechanism_of_action)
                       FILTER (WHERE m.mechanism_of_action IS NOT NULL)),
                   count(*) OVER () AS n
            FROM mechanisms AS m LEFT JOIN drugs AS d ON d.id = m.drug_id
            WHERE m.target_id = ?
            GROUP BY m.drug_id, d.name, d.drug_type, d.max_clinical_stage
            ORDER BY CASE d.max_clinical_stage {stage_case} ELSE 99 END,
                     d.name, m.drug_id
            LIMIT ?
            """,
            [tid, k],
        )
        drugs = [
            KnownDrug(
                drug_id=r[0],
                name=r[1],
                drug_type=r[2],
                max_clinical_stage=r[3],
                action_types=list(r[4] or []),
                mechanisms=list(r[5] or []),
            )
            for r in rows
        ]
        return KnownDrugs(
            release=self.release,
            target_id=tid,
            symbol=symbol,
            n_drugs=rows[0][6] if rows else 0,
            drugs=drugs,
        )

    def essentiality(self, target: str) -> Essentiality:
        """Summarise DepMap CRISPR essentiality of a target.

        Parameters
        ----------
        target : str
            Ensembl gene id or symbol.

        Returns
        -------
        Essentiality
            Core-essential flag, gene effect summary and the most dependent
            tissues (``screened`` is ``False`` when DepMap has no data).
        """
        tid, symbol = self.resolve_target(target)
        row = self.store.one(
            """
            SELECT is_core_essential, n_cell_lines, n_tissues, mean_gene_effect,
                   min_gene_effect, frac_strong_dependency
            FROM essentiality WHERE target_id = ?
            """,
            [tid],
        )
        tissues = [
            TissueEffect(tissue=r[0], n_cell_lines=r[1], mean_gene_effect=_round(r[2]))
            for r in self.store.rows(
                """
                SELECT tissue, n_cell_lines, mean_gene_effect
                FROM essentiality_by_tissue WHERE target_id = ?
                ORDER BY mean_gene_effect, tissue LIMIT ?
                """,
                [tid, TOP_TISSUES],
            )
        ]
        if row is None:
            return Essentiality(
                release=self.release,
                target_id=tid,
                symbol=symbol,
                screened=False,
                is_core_essential=None,
                n_cell_lines=0,
                n_tissues=0,
                mean_gene_effect=None,
                min_gene_effect=None,
                frac_strong_dependency=None,
                most_dependent_tissues=[],
            )
        return Essentiality(
            release=self.release,
            target_id=tid,
            symbol=symbol,
            screened=True,
            is_core_essential=row[0],
            n_cell_lines=row[1],
            n_tissues=row[2],
            mean_gene_effect=_round(row[3]),
            min_gene_effect=_round(row[4]),
            frac_strong_dependency=_round(row[5]),
            most_dependent_tissues=tissues,
        )
