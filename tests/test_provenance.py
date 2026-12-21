"""Tests for the code fingerprint."""

import pytest

from targetbench import provenance


def test_code_fingerprint_is_stable() -> None:
    first = provenance.code_fingerprint()
    assert first is None or len(first) == 64
    assert provenance.code_fingerprint() == first


def test_code_fingerprint_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("no git")

    monkeypatch.setattr(provenance.subprocess, "run", boom)
    assert provenance.code_fingerprint() is None
