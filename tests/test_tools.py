"""Tests for the typed tools and the MCP server."""

import asyncio
import json
from typing import Any

import pytest

from targetbench.mcp_server import TOOL_NAMES, build_server
from targetbench.tools import MAX_K, NotFoundError, TargetBenchTools
from tests import synthetic

G1 = synthetic.gene_id(1)
D2 = synthetic.disease_id(2)


def test_search_target_tiers(tools: TargetBenchTools) -> None:
    result = tools.search_target("gene1", k=5)
    assert result.release == synthetic.RELEASE
    assert result.hits[0].symbol == "GENE1"
    assert result.hits[0].match == "symbol"
    # GENE10..GENE12 follow as symbol prefixes.
    assert [h.match for h in result.hits[1:]] == ["symbol_prefix"] * 3
    assert tools.search_target(G1).hits[0].match == "id"
    assert tools.search_target("GENE2-ALIAS").hits[0].match == "alias"
    assert tools.search_target("famous protein").hits[0].match == "name"
    assert tools.search_target("zzz").hits == []


def test_search_disease_tiers(tools: TargetBenchTools) -> None:
    assert tools.search_disease("EFO:0000002").hits[0].id == D2
    assert tools.search_disease("disease 2").hits[0].match == "name"
    assert tools.search_disease("syndrome 3").hits[0].match == "synonym"
    hits = tools.search_disease("disease", k=3).hits
    assert len(hits) == 3
    assert {h.match for h in hits} == {"name_prefix"}
    assert tools.search_disease("synd").hits[0].match == "synonym_contains"
    assert tools.search_disease("disease 2").hits[0].therapeutic_areas == [
        "synthetic area"
    ]


@pytest.mark.parametrize("k", [0, MAX_K + 1])
def test_k_is_bounded(tools: TargetBenchTools, k: int) -> None:
    with pytest.raises(ValueError, match="k must be"):
        tools.search_target("GENE", k=k)


def test_resolve_target(tools: TargetBenchTools) -> None:
    assert tools.resolve_target("gene1") == (G1, "GENE1")
    assert tools.resolve_target(G1.lower()) == (G1, "GENE1")
    assert tools.resolve_target("OLDGENE3") == (synthetic.gene_id(3), "GENE3")
    # Shared symbol: the gene off chromosome Y wins.
    assert tools.resolve_target("DUP")[0] == synthetic.DUP_X
    with pytest.raises(NotFoundError, match="ambiguous"):
        tools.resolve_target("DUP-ALIAS")
    with pytest.raises(NotFoundError, match="search_target"):
        tools.resolve_target("NOPE")
    with pytest.raises(NotFoundError, match="No target with id"):
        tools.resolve_target("ENSG00000012345")


def test_resolve_disease(tools: TargetBenchTools) -> None:
    assert tools.resolve_disease("Disease 2") == (D2, "disease 2")
    assert tools.resolve_disease("syndrome 2") == (D2, "disease 2")
    with pytest.raises(NotFoundError, match="ambiguous"):
        tools.resolve_disease("shared synonym")
    with pytest.raises(NotFoundError, match="search_disease"):
        tools.resolve_disease("nothing")


def test_get_target(tools: TargetBenchTools) -> None:
    info = tools.get_target("GENE1")
    assert info.id == G1
    assert info.tractability.small_molecule
    assert info.tractability.clinical_precedence
    assert info.tractability.buckets == {"SM": ["Approved Drug", "High-Quality Pocket"]}
    assert info.n_associated_diseases == synthetic.N_DISEASES
    assert info.n_known_drugs == 2
    assert info.is_core_essential is True
    assert tools.get_target("GENE12").is_core_essential is None


def test_top_associated_targets(tools: TargetBenchTools) -> None:
    overall = tools.top_associated_targets(D2, k=3)
    assert overall.datatype is None
    assert overall.disease_name == "disease 2"
    assert [t.symbol for t in overall.targets] == ["FAMOUS", "GENE1", "GENE2"]
    assert [t.rank for t in overall.targets] == [1, 2, 3]
    assert overall.n_associated == 9
    genetic = tools.top_associated_targets(D2, "genetic_association", k=2)
    assert [t.symbol for t in genetic.targets] == ["GENE1", "GENE2"]
    assert genetic.targets[0].score == pytest.approx(0.836)
    assert genetic.n_associated == 8
    assert tools.top_associated_targets(D2, "overall", k=1).datatype is None


def test_unknown_datatype(tools: TargetBenchTools) -> None:
    with pytest.raises(ValueError, match="genetic_association"):
        tools.top_associated_targets(D2, "bogus")


def test_association_score(tools: TargetBenchTools) -> None:
    hit = tools.association_score("GENE2", "disease 2", "genetic_association")
    assert hit.score == pytest.approx(0.766)
    assert hit.rank == 2
    assert hit.n_associated == 8
    miss = tools.association_score("GENE12", D2)
    assert miss.score is None
    assert miss.rank is None
    assert miss.n_associated == 9


def test_known_drugs(tools: TargetBenchTools) -> None:
    drugs = tools.known_drugs_for_target("GENE1")
    assert drugs.n_drugs == 2
    assert [d.name for d in drugs.drugs] == ["DRUGONE", "DRUGTWO"]  # stage order
    assert drugs.drugs[1].action_types == ["BINDING AGENT", "INHIBITOR"]
    assert tools.known_drugs_for_target("GENE1", k=1).drugs[0].drug_id == "CHEMBL1"
    none = tools.known_drugs_for_target("GENE5")
    assert (none.n_drugs, none.drugs) == (0, [])


def test_essentiality(tools: TargetBenchTools) -> None:
    ess = tools.essentiality(G1)
    assert ess.screened
    assert ess.is_core_essential
    assert ess.n_cell_lines == 3
    assert [t.tissue for t in ess.most_dependent_tissues] == ["blood", "lung"]
    absent = tools.essentiality("GENE9")
    assert not absent.screened
    assert absent.most_dependent_tissues == []


def test_tools_accept_store_path(store_path: Any) -> None:
    assert TargetBenchTools(store_path).release == synthetic.RELEASE


def _call(server: Any, name: str, args: dict[str, Any]) -> Any:
    return asyncio.run(server.call_tool(name, args))


def test_mcp_server_lists_read_only_tools(tools: TargetBenchTools) -> None:
    server = build_server(tools)
    listed = asyncio.run(server.list_tools())
    assert sorted(t.name for t in listed) == sorted(TOOL_NAMES)
    for tool in listed:
        assert tool.annotations is not None
        assert tool.annotations.readOnlyHint
        assert tool.outputSchema is not None
    search = next(t for t in listed if t.name == "search_target")
    assert search.inputSchema["properties"]["k"]["maximum"] == MAX_K


def test_mcp_server_calls_tools(tools: TargetBenchTools) -> None:
    server = build_server(tools)
    content, structured = _call(
        server, "top_associated_targets", {"disease_id": D2, "k": 2}
    )
    assert structured["release"] == synthetic.RELEASE
    assert [t["symbol"] for t in structured["targets"]] == ["FAMOUS", "GENE1"]
    assert json.loads(content[0].text)["disease_id"] == D2
    _, ess = _call(server, "essentiality", {"target": "GENE1"})
    assert ess["is_core_essential"] is True


def test_mcp_server_reports_errors(tools: TargetBenchTools) -> None:
    from mcp.server.fastmcp.exceptions import ToolError

    server = build_server(tools)
    with pytest.raises(ToolError, match="search_target"):
        _call(server, "get_target", {"target_id_or_symbol": "NOPE"})


# -- GWAS -------------------------------------------------------------------

D1 = synthetic.disease_id(1)
G3 = synthetic.gene_id(3)


def test_gwas_loci_for_disease(tools: TargetBenchTools) -> None:
    result = tools.gwas_loci_for_disease(D1, k=3)
    assert result.source.startswith("Open Targets Platform test")
    assert (result.n_studies, result.n_credible_sets) == (2, 4)  # QTL excluded
    assert [locus.study_locus_id for locus in result.loci] == ["cs01", "cs03", "cs02"]
    top = result.loci[0]
    assert top.p_value == "2e-30"
    assert top.neg_log10_p == pytest.approx(29.699, abs=1e-3)
    assert (top.chromosome, top.position) == ("1", 1000)
    assert (top.top_gene_symbol, top.top_l2g_score) == ("GENE3", 0.9)
    assert top.trait == "Trait one"
    # The set without statistics sorts last.
    last = tools.gwas_loci_for_disease(D1, k=10).loci[-1]
    assert (last.study_locus_id, last.p_value) == ("cs04", None)
    assert tools.gwas_loci_for_disease(D2).n_credible_sets == 2
    empty = tools.gwas_loci_for_disease(synthetic.disease_id(5))
    assert (empty.n_studies, empty.loci) == (0, [])


def test_l2g_top_genes(tools: TargetBenchTools) -> None:
    result = tools.l2g_top_genes(D1)
    assert [g.symbol for g in result.genes] == ["GENE3", "GENE5", "GENE6"]
    gene3 = result.genes[0]
    assert (gene3.n_credible_sets, gene3.n_studies, gene3.max_l2g) == (3, 2, 0.9)
    assert result.n_genes == 3
    loose = tools.l2g_top_genes(D1, k=1, min_score=0.0)
    assert loose.n_genes == 4
    assert [g.symbol for g in loose.genes] == ["GENE3"]
    with pytest.raises(ValueError, match="threshold"):
        tools.l2g_top_genes(D1, min_score=2.0)


def test_gwas_evidence_for_target(tools: TargetBenchTools) -> None:
    result = tools.gwas_evidence_for_target("GENE3")
    assert (result.n_credible_sets, result.n_top_gene, result.n_studies) == (3, 2, 2)
    assert [locus.study_locus_id for locus in result.loci] == ["cs01", "cs03", "cs02"]
    assert result.loci[2].is_top_gene is False
    assert result.loci[0].disease_ids == [D1, D2]
    assert result.disease_id is None
    by_disease = tools.gwas_evidence_for_target(G3, disease=D2, k=1)
    assert by_disease.disease_name == "disease 2"
    assert by_disease.n_credible_sets == 2
    assert len(by_disease.loci) == 1
    none = tools.gwas_evidence_for_target("GENE9")
    assert (none.n_credible_sets, none.loci) == (0, [])


# -- DepMap -----------------------------------------------------------------


def test_gene_effect_by_tissue(tools: TargetBenchTools) -> None:
    result = tools.gene_effect_by_tissue("GENE1")
    assert result.screened
    assert "DepMap" in result.source
    blood, lung = result.tissues
    assert blood.tissue == "blood"
    assert (blood.n_cell_lines, blood.min_gene_effect) == (2, -1.5)
    assert blood.mean_gene_effect == pytest.approx(-1.35)
    assert blood.frac_strong_dependency == 1.0
    assert (lung.tissue, lung.frac_strong_dependency) == ("lung", 0.0)
    absent = tools.gene_effect_by_tissue("GENE9")
    assert (absent.screened, absent.tissues) == (False, [])


def test_common_essential_genes_in(tools: TargetBenchTools) -> None:
    result = tools.common_essential_genes_in("Blood")
    assert result.tissue == "blood"
    assert result.n_cell_lines == 5
    assert [g.symbol for g in result.genes] == ["TAIL2", "GENE1"]
    assert result.n_genes == 2
    none = tools.common_essential_genes_in("lung", min_fraction=1.0)
    assert [g.symbol for g in none.genes] == ["TAIL2"]
    assert tools.common_essential_genes_in("skin").n_genes == 1
    assert tools.common_essential_genes_in("blood", min_fraction=0.0).n_genes == 7
    assert tools.tissues() == ["blood", "lung", "skin"]
    with pytest.raises(NotFoundError, match="valid: blood, lung, skin"):
        tools.common_essential_genes_in("brain")


# -- Perturb-seq ------------------------------------------------------------


def test_perturbation_effects(tools: TargetBenchTools) -> None:
    result = tools.perturbation_effects("GENE1", k=3)
    assert result.cell_line == "K562"
    assert result.source == "Synthetic screens (figshare 1 v1)"
    # The strongest knockdown is the primary perturbation.
    assert result.perturbation_id == f"1_GENE1_P1_{G1}"
    assert result.other_perturbations == [f"2_GENE1_P2_{G1}"]
    assert (result.n_cells, result.knockdown_fold, result.n_de_genes) == (50, 0.1, 300)
    assert result.n_readouts == 9  # the column with +inf is dropped
    assert [e.rank for e in result.effects] == [1, 2, 3]
    first = result.effects[0]
    assert (first.symbol, first.target_id) == ("GENE1", G1)
    assert first.z == result.on_target_z
    assert first.z < 0
    assert abs(result.effects[0].z) >= abs(result.effects[1].z)
    assert result.effects[1].target_id is None  # readout not in Open Targets
    rpe1 = tools.perturbation_effects("GENE2", cell_line="rpe1")
    assert rpe1.cell_line == "RPE1"
    assert rpe1.n_cells is None
    assert len(rpe1.effects) == 4


def test_perturbation_effects_maps_missing_ensembl_by_symbol(
    tools: TargetBenchTools,
) -> None:
    result = tools.perturbation_effects("FAMOUS")
    assert result.target_id == synthetic.FAMOUS
    assert result.on_target_z is None


def test_perturbation_neighbors(tools: TargetBenchTools) -> None:
    result = tools.perturbation_neighbors("GENE1", k=2)
    assert [n.symbol for n in result.neighbors][0] == "GENE2"
    assert result.neighbors[0].pearson_r > 0.9
    assert result.neighbors[0].target_id == synthetic.gene_id(2)
    assert result.n_de_genes == 300
    gene3 = tools.perturbation_neighbors("GENE3")
    assert gene3.neighbors[0].symbol == "GENE4"
    assert len(gene3.neighbors) == 9  # ten primary perturbations in K562
    assert tools.cell_lines() == ["K562", "RPE1"]
    with pytest.raises(ValueError, match="k must be between 1 and 20"):
        tools.perturbation_neighbors("GENE1", k=21)


def test_perturbation_errors(tools: TargetBenchTools) -> None:
    with pytest.raises(NotFoundError, match="valid: K562, RPE1"):
        tools.perturbation_effects("GENE1", cell_line="HeLa")
    with pytest.raises(NotFoundError, match="perturbed in: RPE1"):
        tools.perturbation_effects("GENE5")
    with pytest.raises(NotFoundError, match="not perturbed in any screen"):
        tools.perturbation_neighbors("GENE9")
    with pytest.raises(NotFoundError, match="search_target"):
        tools.perturbation_effects("NOPE")


def test_mcp_server_calls_evidence_tools(tools: TargetBenchTools) -> None:
    server = build_server(tools)
    _, loci = _call(server, "gwas_loci_for_disease", {"disease": D1, "k": 1})
    assert loci["loci"][0]["top_gene_symbol"] == "GENE3"
    _, genes = _call(server, "l2g_top_genes", {"disease": D1, "min_score": 0.8})
    assert [g["symbol"] for g in genes["genes"]] == ["GENE3"]
    _, effects = _call(server, "perturbation_effects", {"target": "GENE3", "k": 2})
    assert effects["release"] == synthetic.RELEASE
    assert len(effects["effects"]) == 2
    listed = {t.name: t for t in asyncio.run(server.list_tools())}
    neighbors_k = listed["perturbation_neighbors"].inputSchema["properties"]["k"]
    assert neighbors_k["maximum"] == 20
