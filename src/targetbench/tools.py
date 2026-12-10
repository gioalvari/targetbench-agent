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

from targetbench.data.perturbseq import N_NEIGHBORS
from targetbench.store import Store

MAX_K = 50
SCORE_DECIMALS = 4
TOP_TISSUES = 5
DEFAULT_MIN_L2G = 0.5
# DepMap calls a gene common essential when ~90% of lines depend on it.
COMMON_ESSENTIAL_FRACTION = 0.9
FRACTION_EPS = 1e-9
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
KNeighbors = Annotated[
    int,
    Field(ge=1, le=N_NEIGHBORS, description=f"Number of items (1-{N_NEIGHBORS})."),
]
Score = Annotated[float, Field(ge=0.0, le=1.0, description="Value in [0, 1].")]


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
    source : str
        DepMap data version (via Open Targets).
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

    source: str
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


class GwasLocus(BaseModel):
    """One GWAS credible set (study-locus).

    Attributes
    ----------
    rank : int
        1-based rank by p-value (most significant first).
    study_locus_id, study_id : str
        Open Targets credible set and GWAS study ids.
    trait : str or None
        Trait as reported by the study.
    pubmed_id : str or None
        Publication of the study.
    lead_variant_id : str
        Lead variant, ``chr_pos_ref_alt`` on GRCh38.
    chromosome : str or None
        Chromosome.
    position : int or None
        Lead variant position (GRCh38).
    p_value : str or None
        Smallest p-value in the credible set, e.g. ``"3.2e-45"``.
    neg_log10_p : float or None
        ``-log10`` of that p-value.
    beta : float or None
        Reported effect size of that variant.
    fine_mapping_method : str or None
        ``SuSiE``, ``SuSiE-inf`` or ``PICS``.
    top_gene_id, top_gene_symbol : str or None
        Gene with the highest locus-to-gene (L2G) score.
    top_l2g_score : float or None
        Its L2G score in [0, 1].
    """

    rank: int
    study_locus_id: str
    study_id: str
    trait: str | None
    pubmed_id: str | None
    lead_variant_id: str
    chromosome: str | None
    position: int | None
    p_value: str | None
    neg_log10_p: float | None
    beta: float | None
    fine_mapping_method: str | None
    top_gene_id: str | None
    top_gene_symbol: str | None
    top_l2g_score: float | None


class GwasLoci(ToolResult):
    """Result of :meth:`TargetBenchTools.gwas_loci_for_disease`.

    Attributes
    ----------
    source : str
        GWAS data version.
    disease_id, disease_name : str
        Disease identity.
    n_studies : int
        GWAS studies mapped to the disease.
    n_credible_sets : int
        Credible sets of those studies (before truncation to ``k``).
    loci : list[GwasLocus]
        Most significant first.
    """

    source: str
    disease_id: str
    disease_name: str
    n_studies: int
    n_credible_sets: int
    loci: list[GwasLocus]


class L2GGene(BaseModel):
    """A gene prioritised by locus-to-gene scores across a disease's loci.

    Attributes
    ----------
    rank : int
        1-based rank (most supporting studies, then highest L2G score).
    target_id, symbol : str
        Gene identity.
    max_l2g : float
        Highest L2G score over the disease's credible sets.
    n_credible_sets : int
        Credible sets where the gene scores >= ``min_score``.
    n_studies : int
        Distinct studies among those credible sets.
    """

    rank: int
    target_id: str
    symbol: str
    max_l2g: float
    n_credible_sets: int
    n_studies: int


class L2GTopGenes(ToolResult):
    """Result of :meth:`TargetBenchTools.l2g_top_genes`.

    Attributes
    ----------
    source : str
        GWAS data version.
    disease_id, disease_name : str
        Disease identity.
    min_score : float
        L2G threshold applied.
    n_genes : int
        Genes passing the threshold (before truncation to ``k``).
    genes : list[L2GGene]
        Ranked genes.
    """

    source: str
    disease_id: str
    disease_name: str
    min_score: float
    n_genes: int
    genes: list[L2GGene]


class GwasTargetLocus(BaseModel):
    """A GWAS credible set where a target has an L2G score.

    Attributes
    ----------
    rank : int
        1-based rank (highest L2G score first, then p-value).
    study_locus_id, study_id : str
        Credible set and study ids.
    trait : str or None
        Reported trait.
    disease_ids : list[str]
        Diseases the study is mapped to.
    lead_variant_id : str
        Lead variant (``chr_pos_ref_alt``, GRCh38).
    l2g_score : float
        The target's L2G score at this locus.
    is_top_gene : bool
        Whether the target has the highest L2G score at this locus.
    p_value : str or None
        Smallest p-value in the credible set.
    neg_log10_p : float or None
        ``-log10`` of that p-value.
    beta : float or None
        Reported effect size of that variant.
    """

    rank: int
    study_locus_id: str
    study_id: str
    trait: str | None
    disease_ids: list[str]
    lead_variant_id: str
    l2g_score: float
    is_top_gene: bool
    p_value: str | None
    neg_log10_p: float | None
    beta: float | None


class GwasTargetEvidence(ToolResult):
    """Result of :meth:`TargetBenchTools.gwas_evidence_for_target`.

    Attributes
    ----------
    source : str
        GWAS data version.
    target_id, symbol : str
        Target identity.
    disease_id, disease_name : str or None
        Disease filter, if any.
    n_credible_sets : int
        Credible sets where the target has an L2G score (>= 0.05).
    n_top_gene : int
        Of those, credible sets where it is the top L2G gene.
    n_studies : int
        Distinct studies among those credible sets.
    loci : list[GwasTargetLocus]
        Highest L2G score first.
    """

    source: str
    target_id: str
    symbol: str
    disease_id: str | None
    disease_name: str | None
    n_credible_sets: int
    n_top_gene: int
    n_studies: int
    loci: list[GwasTargetLocus]


class TissueGeneEffect(TissueEffect):
    """DepMap gene effect summary in one tissue.

    Attributes
    ----------
    min_gene_effect : float or None
        Most negative Chronos gene effect among the tissue's cell lines.
    frac_strong_dependency : float or None
        Share of the tissue's cell lines with gene effect <= -1.
    """

    min_gene_effect: float | None
    frac_strong_dependency: float | None


class GeneEffectByTissue(ToolResult):
    """Result of :meth:`TargetBenchTools.gene_effect_by_tissue`.

    Attributes
    ----------
    source : str
        DepMap data version (via Open Targets).
    target_id, symbol : str
        Target identity.
    screened : bool
        Whether the target is in the DepMap data.
    tissues : list[TissueGeneEffect]
        Every tissue, most negative mean gene effect first.
    """

    source: str
    target_id: str
    symbol: str
    screened: bool
    tissues: list[TissueGeneEffect]


class TissueEssentialGene(BaseModel):
    """A gene that most cell lines of a tissue depend on.

    Attributes
    ----------
    rank : int
        1-based rank by mean gene effect (most negative first).
    target_id, symbol : str
        Gene identity.
    n_cell_lines : int
        Cell lines of the tissue screened for the gene.
    mean_gene_effect : float or None
        Mean Chronos gene effect in the tissue.
    frac_strong_dependency : float
        Share of those cell lines with gene effect <= -1.
    """

    rank: int
    target_id: str
    symbol: str
    n_cell_lines: int
    mean_gene_effect: float | None
    frac_strong_dependency: float


class TissueEssentialGenes(ToolResult):
    """Result of :meth:`TargetBenchTools.common_essential_genes_in`.

    Attributes
    ----------
    source : str
        DepMap data version (via Open Targets).
    tissue : str
        Tissue name.
    n_cell_lines : int
        Cell lines of the tissue in the data.
    min_fraction : float
        Minimum share of cell lines with gene effect <= -1.
    n_genes : int
        Genes passing the threshold (before truncation to ``k``).
    genes : list[TissueEssentialGene]
        Most negative mean gene effect first.
    """

    source: str
    tissue: str
    n_cell_lines: int
    min_fraction: float
    n_genes: int
    genes: list[TissueEssentialGene]


class ReadoutEffect(BaseModel):
    """Expression change of one readout gene after a perturbation.

    Attributes
    ----------
    rank : int
        1-based rank by ``|z|``.
    gene_id : str
        Readout gene Ensembl id.
    symbol : str or None
        Readout gene symbol (as in the screen).
    target_id : str or None
        Open Targets id of the readout gene, when present in the snapshot.
    z : float
        Pseudo-bulk z-score vs non-targeting controls (signed).
    """

    rank: int
    gene_id: str
    symbol: str | None
    target_id: str | None
    z: float


class PerturbationEffects(ToolResult):
    """Result of :meth:`TargetBenchTools.perturbation_effects`.

    Attributes
    ----------
    source : str
        Perturb-seq data version.
    cell_line : str
        Screen cell line.
    target_id, symbol : str
        Perturbed target.
    perturbation_id : str
        Primary perturbation used (``<id>_<gene>_<transcript>_<ensembl>``).
    transcript : str or None
        Targeted transcript tag.
    n_cells : int or None
        Cells with this perturbation after filtering.
    knockdown_fold : float or None
        Target expression relative to controls (lower: stronger knockdown).
    on_target_z : float or None
        z-score of the target itself (``None`` if not a readout gene).
    n_de_genes : int or None
        Differentially expressed genes (Anderson-Darling test).
    n_readouts : int
        Readout genes measured.
    other_perturbations : list[str]
        Alternative perturbations of the same gene (other transcripts).
    effects : list[ReadoutEffect]
        Largest ``|z|`` first.
    """

    source: str
    cell_line: str
    target_id: str
    symbol: str
    perturbation_id: str
    transcript: str | None
    n_cells: int | None
    knockdown_fold: float | None
    on_target_z: float | None
    n_de_genes: int | None
    n_readouts: int
    other_perturbations: list[str]
    effects: list[ReadoutEffect]


class PerturbationNeighbor(BaseModel):
    """A perturbation with a similar transcriptional profile.

    Attributes
    ----------
    rank : int
        1-based rank by correlation.
    perturbation_id : str
        Neighbouring perturbation.
    target_id : str or None
        Its Open Targets id.
    symbol : str
        Its perturbed gene symbol.
    pearson_r : float
        Pearson correlation of the two profiles over the readout genes.
    n_de_genes : int or None
        Differentially expressed genes of the neighbour.
    """

    rank: int
    perturbation_id: str
    target_id: str | None
    symbol: str
    pearson_r: float
    n_de_genes: int | None


class PerturbationNeighbors(ToolResult):
    """Result of :meth:`TargetBenchTools.perturbation_neighbors`.

    Attributes
    ----------
    source : str
        Perturb-seq data version.
    cell_line : str
        Screen cell line.
    target_id, symbol : str
        Perturbed target.
    perturbation_id : str
        Primary perturbation used.
    n_de_genes : int or None
        Differentially expressed genes of the query perturbation (profiles
        with few DE genes give noisy neighbours).
    neighbors : list[PerturbationNeighbor]
        Most correlated first.
    """

    source: str
    cell_line: str
    target_id: str
    symbol: str
    perturbation_id: str
    n_de_genes: int | None
    neighbors: list[PerturbationNeighbor]


def _round(value: Any) -> float | None:
    """Round a score for output (``None`` passes through)."""
    return None if value is None else round(float(value), SCORE_DECIMALS)


def _p_value(mantissa: Any, exponent: Any) -> str | None:
    """Format a p-value from mantissa and exponent, e.g. ``3.2e-45``."""
    if mantissa is None or exponent is None:
        return None
    return f"{float(mantissa):.3g}e{int(exponent)}"


def _check_score(value: float) -> float:
    """Validate a threshold in [0, 1]."""
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"threshold must be between 0 and 1, got {value}")
    return value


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
        self._tissues: list[str] | None = None
        self._cell_lines: list[str] | None = None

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
                source=self._source("depmap"),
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
            source=self._source("depmap"),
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

    # -- shared helpers for the evidence tools ---------------------------

    def _source(self, family: str) -> str:
        """Return the data version of an evidence family (``meta`` table)."""
        return self.store.meta.get(f"{family}_source", "unknown")

    # -- GWAS -------------------------------------------------------------

    def gwas_loci_for_disease(self, disease: str, k: K = 10) -> GwasLoci:
        """List GWAS credible sets of a disease, most significant first.

        Only studies mapped directly to the disease are used (no ontology
        propagation). The same locus usually appears once per study.

        Parameters
        ----------
        disease : str
            Disease id (e.g. ``MONDO_0005148``) or exact name.
        k : int, default 10
            Credible sets to return (1-50).

        Returns
        -------
        GwasLoci
            Credible sets ranked by p-value, each with its lead variant and
            top locus-to-gene (L2G) gene.
        """
        _check_k(k)
        did, name = self.resolve_disease(disease)
        n_studies, n_sets = self.store.one(
            """
            SELECT count(DISTINCT sd.study_id), count(c.study_locus_id)
            FROM gwas_study_disease AS sd
            LEFT JOIN gwas_credible_set AS c ON c.study_id = sd.study_id
            WHERE sd.disease_id = ?
            """,
            [did],
        ) or (0, 0)
        rows = self.store.rows(
            """
            SELECT c.study_locus_id, c.study_id, s.trait, s.pubmed_id,
                   c.lead_variant_id, c.chromosome, c.position,
                   c.p_value_mantissa, c.p_value_exponent, c.neg_log10_p, c.beta,
                   c.fine_mapping_method, c.top_target_id, t.symbol,
                   c.top_l2g_score
            FROM gwas_study_disease AS sd
            JOIN gwas_credible_set AS c ON c.study_id = sd.study_id
            JOIN gwas_study AS s ON s.study_id = sd.study_id
            LEFT JOIN targets AS t ON t.id = c.top_target_id
            WHERE sd.disease_id = ?
            ORDER BY c.neg_log10_p DESC NULLS LAST, c.study_locus_id
            LIMIT ?
            """,
            [did, k],
        )
        loci = [
            GwasLocus(
                rank=i,
                study_locus_id=r[0],
                study_id=r[1],
                trait=r[2],
                pubmed_id=r[3],
                lead_variant_id=r[4],
                chromosome=r[5],
                position=r[6],
                p_value=_p_value(r[7], r[8]),
                neg_log10_p=_round(r[9]),
                beta=_round(r[10]),
                fine_mapping_method=r[11],
                top_gene_id=r[12],
                top_gene_symbol=r[13],
                top_l2g_score=_round(r[14]),
            )
            for i, r in enumerate(rows, start=1)
        ]
        return GwasLoci(
            release=self.release,
            source=self._source("gwas"),
            disease_id=did,
            disease_name=name,
            n_studies=n_studies,
            n_credible_sets=n_sets,
            loci=loci,
        )

    def l2g_top_genes(
        self, disease: str, k: K = 10, min_score: Score = DEFAULT_MIN_L2G
    ) -> L2GTopGenes:
        """Rank genes by locus-to-gene (L2G) support across a disease's GWAS.

        Parameters
        ----------
        disease : str
            Disease id or exact name.
        k : int, default 10
            Genes to return (1-50).
        min_score : float, default 0.5
            Minimum L2G score for a credible set to count for a gene.

        Returns
        -------
        L2GTopGenes
            Genes ranked by the number of distinct studies with a credible
            set scoring >= ``min_score``, then by maximum L2G score.
        """
        _check_k(k)
        _check_score(min_score)
        did, name = self.resolve_disease(disease)
        rows = self.store.rows(
            """
            WITH hits AS (
                SELECT l.target_id, l.score, c.study_id, c.study_locus_id
                FROM gwas_study_disease AS sd
                JOIN gwas_credible_set AS c ON c.study_id = sd.study_id
                JOIN gwas_l2g AS l ON l.study_locus_id = c.study_locus_id
                WHERE sd.disease_id = ? AND l.score >= ?
            ),
            genes AS (
                SELECT target_id, max(score) AS max_l2g,
                       count(DISTINCT study_locus_id) AS n_sets,
                       count(DISTINCT study_id) AS n_studies
                FROM hits GROUP BY target_id
            )
            SELECT g.target_id, t.symbol, g.max_l2g, g.n_sets, g.n_studies,
                   count(*) OVER () AS n
            FROM genes AS g JOIN targets AS t ON t.id = g.target_id
            ORDER BY g.n_studies DESC, g.max_l2g DESC, g.target_id
            LIMIT ?
            """,
            [did, min_score, k],
        )
        genes = [
            L2GGene(
                rank=i,
                target_id=r[0],
                symbol=r[1],
                max_l2g=_round(r[2]) or 0.0,
                n_credible_sets=r[3],
                n_studies=r[4],
            )
            for i, r in enumerate(rows, start=1)
        ]
        return L2GTopGenes(
            release=self.release,
            source=self._source("gwas"),
            disease_id=did,
            disease_name=name,
            min_score=min_score,
            n_genes=rows[0][5] if rows else 0,
            genes=genes,
        )

    def gwas_evidence_for_target(
        self, target: str, disease: str | None = None, k: K = 10
    ) -> GwasTargetEvidence:
        """List GWAS credible sets where a target has a locus-to-gene score.

        Parameters
        ----------
        target : str
            Ensembl gene id or symbol.
        disease : str, optional
            Restrict to studies mapped to this disease (id or exact name).
        k : int, default 10
            Credible sets to return (1-50).

        Returns
        -------
        GwasTargetEvidence
            Counts and credible sets, highest L2G score first.
        """
        _check_k(k)
        tid, symbol = self.resolve_target(target)
        did, name = self.resolve_disease(disease) if disease else (None, None)
        hits = """
            WITH hits AS (
                SELECT l.study_locus_id, l.score, c.study_id, c.lead_variant_id,
                       c.p_value_mantissa, c.p_value_exponent, c.neg_log10_p,
                       c.beta, c.top_target_id = l.target_id AS is_top
                FROM gwas_l2g AS l
                JOIN gwas_credible_set AS c ON c.study_locus_id = l.study_locus_id
                WHERE l.target_id = $t AND (
                    CAST($d AS VARCHAR) IS NULL OR c.study_id IN (
                        SELECT study_id FROM gwas_study_disease
                        WHERE disease_id = $d
                    )
                )
            )
        """
        params = {"t": tid, "d": did}
        n_sets, n_top, n_studies = self.store.one(
            hits + "SELECT count(*), count(*) FILTER (WHERE is_top), "
            "count(DISTINCT study_id) FROM hits",
            params,
        ) or (0, 0, 0)
        rows = self.store.rows(
            hits
            + """
            SELECT h.study_locus_id, h.study_id, s.trait, s.disease_ids,
                   h.lead_variant_id, h.score, h.is_top, h.p_value_mantissa,
                   h.p_value_exponent, h.neg_log10_p, h.beta
            FROM hits AS h JOIN gwas_study AS s ON s.study_id = h.study_id
            ORDER BY h.score DESC, h.neg_log10_p DESC NULLS LAST, h.study_locus_id
            LIMIT $k
            """,
            {**params, "k": k},
        )
        loci = [
            GwasTargetLocus(
                rank=i,
                study_locus_id=r[0],
                study_id=r[1],
                trait=r[2],
                disease_ids=list(r[3] or []),
                lead_variant_id=r[4],
                l2g_score=_round(r[5]) or 0.0,
                is_top_gene=bool(r[6]),
                p_value=_p_value(r[7], r[8]),
                neg_log10_p=_round(r[9]),
                beta=_round(r[10]),
            )
            for i, r in enumerate(rows, start=1)
        ]
        return GwasTargetEvidence(
            release=self.release,
            source=self._source("gwas"),
            target_id=tid,
            symbol=symbol,
            disease_id=did,
            disease_name=name,
            n_credible_sets=n_sets,
            n_top_gene=n_top,
            n_studies=n_studies,
            loci=loci,
        )

    # -- DepMap -----------------------------------------------------------

    def tissues(self) -> list[str]:
        """Return the DepMap tissue names present in the store.

        Returns
        -------
        list[str]
            Sorted tissue names.
        """
        if self._tissues is None:
            self._tissues = [
                r[0]
                for r in self.store.rows(
                    "SELECT DISTINCT tissue FROM essentiality_by_tissue "
                    "WHERE tissue IS NOT NULL ORDER BY 1"
                )
            ]
        return self._tissues

    def _resolve_tissue(self, tissue: str) -> str:
        """Match a tissue name case-insensitively."""
        query = tissue.strip().lower()
        for name in self.tissues():
            if name.lower() == query:
                return name
        raise NotFoundError(
            f"Unknown tissue {tissue!r}; valid: {', '.join(self.tissues())}"
        )

    def gene_effect_by_tissue(self, target: str) -> GeneEffectByTissue:
        """Summarise DepMap CRISPR gene effect of a target in every tissue.

        Parameters
        ----------
        target : str
            Ensembl gene id or symbol.

        Returns
        -------
        GeneEffectByTissue
            Per tissue: cell lines, mean and minimum Chronos gene effect and
            share of cell lines with gene effect <= -1; most negative mean
            first (``screened`` is ``False`` when DepMap has no data).
        """
        tid, symbol = self.resolve_target(target)
        rows = self.store.rows(
            """
            SELECT tissue, n_cell_lines, mean_gene_effect, min_gene_effect,
                   frac_strong_dependency
            FROM essentiality_by_tissue WHERE target_id = ?
            ORDER BY mean_gene_effect NULLS LAST, tissue
            """,
            [tid],
        )
        tissues = [
            TissueGeneEffect(
                tissue=r[0],
                n_cell_lines=r[1],
                mean_gene_effect=_round(r[2]),
                min_gene_effect=_round(r[3]),
                frac_strong_dependency=_round(r[4]),
            )
            for r in rows
        ]
        return GeneEffectByTissue(
            release=self.release,
            source=self._source("depmap"),
            target_id=tid,
            symbol=symbol,
            screened=bool(tissues),
            tissues=tissues,
        )

    def common_essential_genes_in(
        self,
        tissue: str,
        k: K = 20,
        min_fraction: Score = COMMON_ESSENTIAL_FRACTION,
    ) -> TissueEssentialGenes:
        """List genes that most DepMap cell lines of a tissue depend on.

        Parameters
        ----------
        tissue : str
            DepMap tissue name as given by Open Targets (case-insensitive),
            e.g. ``Lung`` or ``Haematopoietic and lymphoid tissue``.
        k : int, default 20
            Genes to return (1-50).
        min_fraction : float, default 0.9
            Minimum share of the tissue's cell lines with gene effect <= -1.

        Returns
        -------
        TissueEssentialGenes
            Genes passing the threshold, most negative mean gene effect first.
        """
        _check_k(k)
        _check_score(min_fraction)
        name = self._resolve_tissue(tissue)
        (n_lines,) = self.store.one(
            "SELECT max(n_cell_lines) FROM essentiality_by_tissue WHERE tissue = ?",
            [name],
        ) or (0,)
        rows = self.store.rows(
            """
            SELECT e.target_id, t.symbol, e.n_cell_lines, e.mean_gene_effect,
                   e.frac_strong_dependency, count(*) OVER () AS n
            FROM essentiality_by_tissue AS e
            JOIN targets AS t ON t.id = e.target_id
            WHERE e.tissue = ? AND e.frac_strong_dependency >= ?
            ORDER BY e.mean_gene_effect, e.target_id
            LIMIT ?
            """,
            [name, min_fraction - FRACTION_EPS, k],
        )
        genes = [
            TissueEssentialGene(
                rank=i,
                target_id=r[0],
                symbol=r[1],
                n_cell_lines=r[2],
                mean_gene_effect=_round(r[3]),
                frac_strong_dependency=_round(r[4]) or 0.0,
            )
            for i, r in enumerate(rows, start=1)
        ]
        return TissueEssentialGenes(
            release=self.release,
            source=self._source("depmap"),
            tissue=name,
            n_cell_lines=n_lines or 0,
            min_fraction=min_fraction,
            n_genes=rows[0][5] if rows else 0,
            genes=genes,
        )

    # -- Perturb-seq ------------------------------------------------------

    def cell_lines(self) -> list[str]:
        """Return the Perturb-seq cell lines present in the store.

        Returns
        -------
        list[str]
            Sorted cell line labels, e.g. ``["K562", "RPE1"]``.
        """
        if self._cell_lines is None:
            self._cell_lines = [
                r[0]
                for r in self.store.rows(
                    "SELECT DISTINCT cell_line FROM perturb_meta ORDER BY 1"
                )
            ]
        return self._cell_lines

    def _resolve_cell_line(self, cell_line: str) -> str:
        """Match a cell line label case-insensitively."""
        if not self.cell_lines():
            raise NotFoundError(
                "This store has no Perturb-seq screens; fetch replogle2022 and "
                "rebuild the store"
            )
        query = cell_line.strip().upper()
        for name in self.cell_lines():
            if name.upper() == query:
                return name
        raise NotFoundError(
            f"Unknown cell line {cell_line!r}; valid: {', '.join(self.cell_lines())}"
        )

    def _perturbations(
        self, target: str, cell_line: str
    ) -> tuple[str, str, str, list[tuple[Any, ...]]]:
        """Resolve target and cell line; return its perturbations, best first."""
        tid, symbol = self.resolve_target(target)
        cell = self._resolve_cell_line(cell_line)
        rows = self.store.rows(
            """
            SELECT perturbation_id, transcript, n_cells, knockdown_fold,
                   on_target_z, n_de_genes, n_readouts
            FROM perturb_meta WHERE cell_line = ? AND target_id = ?
            ORDER BY is_primary DESC, knockdown_fold NULLS LAST,
                     n_cells DESC NULLS LAST, perturbation_id
            """,
            [cell, tid],
        )
        if not rows:
            others = [
                r[0]
                for r in self.store.rows(
                    "SELECT DISTINCT cell_line FROM perturb_meta "
                    "WHERE target_id = ? ORDER BY 1",
                    [tid],
                )
            ]
            hint = (
                f"perturbed in: {', '.join(others)}"
                if others
                else f"not perturbed in any screen ({', '.join(self.cell_lines())})"
            )
            raise NotFoundError(f"{symbol} ({tid}) is not perturbed in {cell}; {hint}")
        return tid, symbol, cell, rows

    def perturbation_effects(
        self, target: str, cell_line: str = "K562", k: K = 20
    ) -> PerturbationEffects:
        """Top transcriptional effects of knocking down a gene (Perturb-seq).

        CRISPRi Perturb-seq (Replogle et al. 2022): pseudo-bulk expression
        z-scores of readout genes in cells carrying the perturbation, versus
        non-targeting controls.

        Parameters
        ----------
        target : str
            Ensembl gene id or symbol of the perturbed gene.
        cell_line : str, default "K562"
            ``K562`` (genome-wide) or ``RPE1`` (essential genes).
        k : int, default 20
            Readout genes to return (1-50).

        Returns
        -------
        PerturbationEffects
            Knockdown QC and readout genes with the largest ``|z|`` (signed).
        """
        _check_k(k)
        tid, symbol, cell, perturbations = self._perturbations(target, cell_line)
        best = perturbations[0]
        effects = [
            ReadoutEffect(rank=r[0], gene_id=r[1], symbol=r[2], target_id=r[3], z=r[4])
            for r in self.store.rows(
                """
                SELECT rank, readout_id, readout_symbol, readout_target_id,
                       round(z, ?)
                FROM perturb_effect WHERE cell_line = ? AND perturbation_id = ?
                ORDER BY rank LIMIT ?
                """,
                [SCORE_DECIMALS, cell, best[0], k],
            )
        ]
        return PerturbationEffects(
            release=self.release,
            source=self._source("perturbseq"),
            cell_line=cell,
            target_id=tid,
            symbol=symbol,
            perturbation_id=best[0],
            transcript=best[1],
            n_cells=best[2],
            knockdown_fold=_round(best[3]),
            on_target_z=_round(best[4]),
            n_de_genes=best[5],
            n_readouts=best[6],
            other_perturbations=[r[0] for r in perturbations[1:]],
            effects=effects,
        )

    def perturbation_neighbors(
        self, target: str, cell_line: str = "K562", k: KNeighbors = 10
    ) -> PerturbationNeighbors:
        """Perturbations with the most similar transcriptional profile.

        Pearson correlation of pseudo-bulk Perturb-seq profiles (Replogle et
        al. 2022) over all readout genes; members of the same complex or
        pathway tend to be neighbours.

        Parameters
        ----------
        target : str
            Ensembl gene id or symbol of the perturbed gene.
        cell_line : str, default "K562"
            ``K562`` (genome-wide) or ``RPE1`` (essential genes).
        k : int, default 10
            Neighbours to return (1-20).

        Returns
        -------
        PerturbationNeighbors
            Most correlated perturbations of other genes first.
        """
        if not 1 <= k <= N_NEIGHBORS:
            raise ValueError(f"k must be between 1 and {N_NEIGHBORS}, got {k}")
        tid, symbol, cell, perturbations = self._perturbations(target, cell_line)
        best = perturbations[0]
        neighbors = [
            PerturbationNeighbor(
                rank=r[0],
                perturbation_id=r[1],
                target_id=r[2],
                symbol=r[3],
                pearson_r=_round(r[4]) or 0.0,
                n_de_genes=r[5],
            )
            for r in self.store.rows(
                """
                SELECT n.rank, n.neighbor_id, m.target_id, m.gene_symbol,
                       n.pearson_r, m.n_de_genes
                FROM perturb_neighbors AS n
                JOIN perturb_meta AS m
                    ON m.cell_line = n.cell_line
                    AND m.perturbation_id = n.neighbor_id
                WHERE n.cell_line = ? AND n.perturbation_id = ?
                ORDER BY n.rank LIMIT ?
                """,
                [cell, best[0], k],
            )
        ]
        return PerturbationNeighbors(
            release=self.release,
            source=self._source("perturbseq"),
            cell_line=cell,
            target_id=tid,
            symbol=symbol,
            perturbation_id=best[0],
            n_de_genes=best[5],
            neighbors=neighbors,
        )
