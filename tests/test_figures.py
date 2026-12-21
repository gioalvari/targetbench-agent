"""Tests for scripts/make_figures.py: validation gate and split-derived labels."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from targetbench.benchmark import write_benchmark
from tests.test_run_validation import make_run, questions, write_run

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_figures.py"


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("make_figures", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_figures"] = module
    spec.loader.exec_module(module)
    return module


mf = _module()
TEST_QS = questions(4)
DEV_QS = questions(2, "d")


@pytest.fixture
def bench(tmp_path: Path) -> Path:
    directory = tmp_path / "bench"
    directory.mkdir()
    write_benchmark({"dev": DEV_QS, "test": TEST_QS}, directory, {"seed": 0})
    return directory


def _write_six(
    root: Path, split: str, bench: Path, skip: tuple[str, str] | None = None
) -> None:
    qs = TEST_QS if split == "test" else DEV_QS
    for model in mf.MODELS:
        for cond in mf.CONDITIONS:
            if (model, cond) != skip:
                write_run(root, make_run(qs, model, cond, split, bench))


def _main(tmp_path: Path, bench: Path, *extra: str) -> tuple[Path, Path]:
    figs, results = tmp_path / "figs", tmp_path / "res"
    mf.main(
        [
            "--runs-dir",
            str(tmp_path / "runs"),
            "--benchmark-dir",
            str(bench),
            "--rag-dir",
            str(tmp_path / "rag"),
            "--fig-dir",
            str(figs),
            "--results-dir",
            str(results),
            *extra,
        ]
    )
    return figs, results


def test_test_split_needs_confirmation(tmp_path: Path, bench: Path) -> None:
    _write_six(tmp_path / "runs", "test", bench)
    with pytest.raises(SystemExit) as exc:
        _main(tmp_path, bench, "--split", "test")
    assert exc.value.code == 2
    with pytest.raises(SystemExit):
        _main(tmp_path, bench, "--split", "test", "--confirm-frozen", "--allow-partial")
    figs, results = _main(tmp_path, bench, "--split", "test", "--confirm-frozen")
    svg = (figs / "accuracy_by_condition.svg").read_text()
    assert "Test split, 8 questions per run" in svg
    assert "n = 4 per cell" in (figs / "accuracy_by_template.svg").read_text()
    assert (results / "accuracy_by_template_test.csv").exists()
    assert not list(figs.glob("*_test.*"))


def test_dev_labels_and_names(tmp_path: Path, bench: Path) -> None:
    _write_six(tmp_path / "runs", "dev", bench)
    figs, results = _main(tmp_path, bench, "--split", "dev")
    names = {p.name for p in figs.iterdir()}
    for stem in (
        "accuracy_by_condition",
        "accuracy_by_template",
        "rag_evidence",
        "reliability_qwen4",
        "cost_accuracy",
    ):
        assert {f"{stem}_dev.png", f"{stem}_dev.svg"} <= names
    assert "accuracy_by_condition.svg" not in names
    svg = (figs / "accuracy_by_condition_dev.svg").read_text()
    assert "Dev split, 4 questions per run" in svg
    assert "400 questions" not in svg
    heat = (figs / "accuracy_by_template_dev.svg").read_text()
    assert "n = 2 per cell" in heat and "(dev)" in heat
    rows = (results / "accuracy_by_template_dev.csv").read_text().splitlines()
    assert len(rows) == 1 + 6 * 2


def test_missing_run(tmp_path: Path, bench: Path) -> None:
    _write_six(tmp_path / "runs", "dev", bench, skip=("qwen3.5-9b", "agent"))
    with pytest.raises(SystemExit) as exc:
        _main(tmp_path, bench, "--split", "dev")
    assert exc.value.code == 2
    assert not (tmp_path / "figs").exists()


def test_wrong_model_and_ids(tmp_path: Path, bench: Path) -> None:
    runs = tmp_path / "runs"
    _write_six(runs, "dev", bench, skip=("qwen3.5-9b", "rag"))
    wrong = make_run(DEV_QS, "qwen4-35b-a3b", "rag", "dev", bench)
    wrong.meta["run_id"] = wrong.run_id = "dev__rag__qwen3.5-9b"
    write_run(runs, wrong)
    with pytest.raises(ValueError, match="model 'qwen4-35b-a3b'"):
        mf.load_runs(runs, "dev", tmp_path / "rag", benchmark_dir=bench)


@pytest.mark.parametrize(
    ("field", "value"), [("condition", "agent"), ("split", "test"), ("run_id", "x")]
)
def test_slot_must_match_its_run(
    tmp_path: Path, bench: Path, field: str, value: str
) -> None:
    runs = tmp_path / "runs"
    _write_six(runs, "dev", bench, skip=("qwen3.5-9b", "rag"))
    run = make_run(DEV_QS, "qwen3.5-9b", "rag", "dev", bench)
    write_run(runs, run)
    path = runs / run.run_id / "run.json"
    data = json.loads(path.read_text())
    data[field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=f"{field} '{value}'"):
        mf.load_runs(runs, "dev", tmp_path / "rag", benchmark_dir=bench)


def test_partial_dev(tmp_path: Path, bench: Path) -> None:
    runs = tmp_path / "runs"
    _write_six(runs, "dev", bench, skip=("qwen3.5-9b", "rag"))
    write_run(runs, make_run(DEV_QS[:3], "qwen3.5-9b", "rag", "dev", bench, limit=3))
    with pytest.raises(ValueError, match="missing"):
        mf.load_runs(runs, "dev", tmp_path / "rag", benchmark_dir=bench)
    # Partial but unpaired: refused before any output.
    with pytest.raises(SystemExit):
        _main(tmp_path, bench, "--split", "dev", "--allow-partial")
    assert not (tmp_path / "figs").exists() and not (tmp_path / "res").exists()


def test_partial_dev_paired(tmp_path: Path, bench: Path) -> None:
    runs = tmp_path / "runs"
    for model in mf.MODELS:
        for cond in mf.CONDITIONS:
            write_run(runs, make_run(DEV_QS[:3], model, cond, "dev", bench, limit=3))
    _, labels = mf.load_runs(
        runs, "dev", tmp_path / "rag", benchmark_dir=bench, allow_partial=True
    )
    assert labels.n_questions == 3 and labels.cell_n == "n = 1-2 per cell"
    figs, _ = _main(tmp_path, bench, "--split", "dev", "--allow-partial")
    assert (
        "Dev split, 3 questions per run"
        in (figs / "accuracy_by_condition_dev.svg").read_text()
    )


def test_empty_partial_dev(tmp_path: Path, bench: Path) -> None:
    runs = tmp_path / "runs"
    for model in mf.MODELS:
        for cond in mf.CONDITIONS:
            write_run(runs, make_run([], model, cond, "dev", bench, limit=1))
    with pytest.raises(ValueError, match="no question"):
        mf.load_runs(
            runs, "dev", tmp_path / "rag", benchmark_dir=bench, allow_partial=True
        )


def test_empty_evidence_group_not_drawn(tmp_path: Path, bench: Path) -> None:
    _write_six(tmp_path / "runs", "dev", bench)
    runs, labels = mf.load_runs(
        tmp_path / "runs", "dev", tmp_path / "rag", benchmark_dir=bench
    )
    hit = runs[("qwen3.5-9b", "rag")]
    hit.records[:] = [r.model_copy(update={"evidence_hit": True}) for r in hit.records]
    with pytest.raises(ValueError, match="empty group"):
        mf._accuracy([])
    mf.fig_rag_evidence(runs, tmp_path, labels)
    svg = (tmp_path / "rag_evidence_dev.svg").read_text()
    assert svg.count("no data") == 3  # one model's "missing", both of the other
