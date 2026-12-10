"""Provenance of generated artefacts: the git state of the working tree."""

import subprocess


def git_state() -> tuple[str, bool]:
    """Return the current commit and whether ``src/`` has local changes.

    Returns
    -------
    tuple[str, bool]
        Commit sha (``"unknown"`` outside git) and the dirty flag (``True``
        when unknown).
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", "src"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True
    return commit, bool(status)
