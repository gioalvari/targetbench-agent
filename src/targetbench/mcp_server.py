"""MCP server exposing the targetbench tools over stdio.

Any MCP client (Claude Desktop, OpenCode, custom agents) gets the typed,
read-only tools of :class:`targetbench.tools.TargetBenchTools`::

    tbench serve --store data/targetbench.duckdb

Each tool returns a pydantic model (structured output) carrying the snapshot
``release``. Lookup errors surface as MCP tool errors with a hint.
"""

from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from targetbench.tools import TargetBenchTools

SERVER_NAME = "targetbench"
READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
TOOL_NAMES = (
    "search_target",
    "search_disease",
    "get_target",
    "top_associated_targets",
    "association_score",
    "known_drugs_for_target",
    "essentiality",
)
INSTRUCTIONS = (
    "Drug-target discovery tools over a frozen Open Targets Platform snapshot "
    "(release {release}). Resolve free-text names with search_target / "
    "search_disease first, then query by id. Association scores are direct "
    "(not propagated through the ontology) and lie in [0, 1]."
)


def build_server(tools: TargetBenchTools | Path) -> FastMCP:
    """Create the MCP server bound to one store.

    Parameters
    ----------
    tools : TargetBenchTools or Path
        Tool instance, or path of the DuckDB store to open.

    Returns
    -------
    FastMCP
        Server with the read-only tools of :data:`TOOL_NAMES` registered.
    """
    impl = tools if isinstance(tools, TargetBenchTools) else TargetBenchTools(tools)
    server = FastMCP(
        SERVER_NAME, instructions=INSTRUCTIONS.format(release=impl.release)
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
