"""Tests for the protocol deposit (``tbench freeze-protocol``)."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from targetbench import cli, deposit
from targetbench.benchmark import write_benchmark
from tests.test_hypotheses import QUESTIONS

runner = CliRunner()


def _repo(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "repo"
    bench = root / "benchmark" / "v1"
    bench.mkdir(parents=True)
    write_benchmark({"dev": QUESTIONS, "test": QUESTIONS}, bench, {"seed": 0})
    (root / "configs").mkdir()
    (root / "configs" / "models.yaml").write_text("models: {}\n")
    (root / "uv.lock").write_text("lock\n")
    (root / "pyproject.toml").write_text("[project]\n")
    (root / "PROTOCOL.md").write_text('# protocol\n{"answer": <answer>}\n')
    (root / "CITATION.cff").write_text("cff-version: 1.2.0\n")
    rag = root / "data" / "rag"
    rag.mkdir(parents=True)
    (rag / "cards.json").write_text('{"n_cards": 1}\n')
    (rag / "index.json").write_text('{"bm25": {}}\n')
    (rag / "embeddings.npy").write_bytes(b"\x00\x01")
    return root, rag


def test_git_tree_state_outside_git(tmp_path: Path) -> None:
    assert deposit.git_tree_state(tmp_path) == ("unknown", True)
    assert deposit.git_tree_state(tmp_path / "missing") == ("unknown", True)


def test_write_deposit(tmp_path: Path) -> None:
    root, rag = _repo(tmp_path)
    out = tmp_path / "deposit" / deposit.DEPOSIT_NAME
    with pytest.raises(ValueError, match="local changes"):
        deposit.write_deposit(root, out, rag)
    files = deposit.write_deposit(root, out, rag, allow_dirty=True)
    names = {p.relative_to(out).as_posix() for p in files}
    assert {
        "PROTOCOL.md",
        "CITATION.cff",
        "MANIFEST.json",
        "configs/models.yaml",
        "rag/cards.json",
        "rag/index.json",
        "checksums.json",
        "zenodo.json",
        "README.md",
    } == names
    assert not list(out.rglob("*.jsonl"))
    sums = json.loads((out / "checksums.json").read_text())
    assert set(sums["files"]) >= {
        "benchmark/v1/dev.jsonl",
        "benchmark/v1/test.jsonl",
        "benchmark/v1/MANIFEST.json",
        "configs/models.yaml",
        "uv.lock",
        "PROTOCOL.md",
    }
    assert set(sums["rag"]) == {"cards.json", "index.json", "embeddings.npy"}
    meta = json.loads((out / "zenodo.json").read_text())["metadata"]
    assert meta["license"] == "cc-by-4.0"
    assert meta["creators"] == [{"name": "Alvari, Giordano"}]
    assert meta["related_identifiers"][0]["identifier"] == deposit.REPO_URL
    readme = (out / "README.md").read_text()
    assert sums["files"]["benchmark/v1/test.jsonl"] in readme
    # Rewriting replaces the directory; a missing RAG dir gives no hashes.
    deposit.write_deposit(root, out, tmp_path / "none", allow_dirty=True)
    assert json.loads((out / "checksums.json").read_text())["rag"] == {}
    assert not (out / "rag").exists()


def test_write_deposit_refuses_question_records(tmp_path: Path) -> None:
    root, rag = _repo(tmp_path)
    (root / "PROTOCOL.md").write_text('{"answer_type": "category"}\n')
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="question records"):
        deposit.write_deposit(root, out, rag, allow_dirty=True)
    assert not out.exists()


def test_cli_freeze_protocol(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, rag = _repo(tmp_path)
    monkeypatch.chdir(root)
    out = root / "deposit" / "x"
    args = ["freeze-protocol", "--out-dir", str(out), "--rag-dir", str(rag)]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 2 and "local changes" in result.output
    monkeypatch.setattr(deposit, "git_tree_state", lambda _: ("abc123", False))
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    sums = json.loads((out / "checksums.json").read_text())
    assert sums["git"] == {
        "repository": deposit.REPO_URL,
        "commit": "abc123",
        "dirty": False,
    }
    assert "tree/abc123" in (out / "zenodo.json").read_text()
