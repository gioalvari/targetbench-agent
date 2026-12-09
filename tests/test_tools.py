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
