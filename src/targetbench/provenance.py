"""Provenance of generated artefacts: the git state of the working tree."""

import hashlib
import subprocess
from pathlib import Path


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


def code_fingerprint() -> str | None:
    """Return a hash of the uncommitted changes under ``src/``.

    Two runs on the same commit with the same dirty working tree get the same
    fingerprint; a clean tree hashes the empty diff.

    Returns
    -------
    str or None
        SHA-256 of ``git diff HEAD -- src`` plus the contents of untracked
        files under ``src/``; ``None`` outside git.
    """
    try:
        diff = subprocess.run(
            ["git", "diff", "HEAD", "--binary", "--", "src"],
            capture_output=True,
            check=True,
        ).stdout
        untracked = subprocess.run(
            ["git", "ls-files", "--others", "--exclude-standard", "-z", "--", "src"],
            capture_output=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    digest = hashlib.sha256(diff)
    for name in sorted(n for n in untracked.split(b"\0") if n):
        digest.update(b"\0" + name + b"\0")
        try:
            digest.update(Path(name.decode()).read_bytes())
        except OSError:
            digest.update(b"<unreadable>")
    return digest.hexdigest()
