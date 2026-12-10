"""MCP server exposing the targetbench tools over stdio.

Any MCP client (Claude Desktop, OpenCode, custom agents) gets the typed,
read-only tools of :class:`targetbench.tools.TargetBenchTools`::

    tbench serve --store data/targetbench.duckdb

Each tool returns a pydantic model (structured output) carrying the snapshot
``release``. Lookup errors surface as MCP tool errors with a hint.
"""

from pathlib import Path
from typing import Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from targetbench.tools import TargetBenchTools

SERVER_NAME = "targetbench"
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
TOOL_NAMES = (
    "search_target",
    "search_disease",
    "get_target",
    "top_associated_targets",
    "association_score",
    "known_drugs_for_target",
    "essentiality",
    "gene_effect_by_tissue",
    "common_essential_genes_in",
    "gwas_loci_for_disease",
    "l2g_top_genes",
    "gwas_evidence_for_target",
    "perturbation_effects",
    "perturbation_neighbors",
)
INSTRUCTIONS = (
    "Drug-target discovery tools over a frozen Open Targets Platform snapshot "
    "(release {release}): associations, tractability, drugs, DepMap "
    "essentiality, GWAS credible sets with locus-to-gene (L2G) scores, and "
    "Perturb-seq knockdown profiles (Replogle et al. 2022, K562 and RPE1). "
    "Resolve free-text names with search_target / search_disease first, then "
    "query by id. Association scores are direct (not propagated through the "
    "ontology) and lie in [0, 1]. Every output carries its release and source."
)


def build_server(
    tools: TargetBenchTools | Path, log_level: LogLevel = "INFO"
) -> FastMCP:
    """Create the MCP server bound to one store.

    Parameters
    ----------
    tools : TargetBenchTools or Path
        Tool instance, or path of the DuckDB store to open.
    log_level : str, default "INFO"
        FastMCP log level (stderr).

    Returns
    -------
    FastMCP
        Server with the read-only tools of :data:`TOOL_NAMES` registered.
    """
    impl = tools if isinstance(tools, TargetBenchTools) else TargetBenchTools(tools)
    server = FastMCP(
        SERVER_NAME,
        instructions=INSTRUCTIONS.format(release=impl.release),
        log_level=log_level,
    )
    for name in TOOL_NAMES:
        method = getattr(impl, name)
        description = (method.__doc__ or "").strip()
        server.add_tool(
            method,
            name=name,
            description=description,
            annotations=READ_ONLY,
            structured_output=True,
        )
    return server
