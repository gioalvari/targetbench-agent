"""``python -m targetbench``: same as the ``tbench`` command."""

from targetbench.cli import app

if __name__ == "__main__":  # pragma: no cover - run by the MCP agent's server
    app(prog_name="tbench")
