"""Tests for the shared run consistency checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from targetbench import cli
from targetbench.analysis import Run, load_run
from targetbench.benchmark import MANIFEST_NAME, sha256_file, write_benchmark
from targetbench.eval import RECORDS_NAME, RUN_NAME, QuestionRecord
from targetbench.questions import Question
from targetbench.run_validation import RunValidationError, validate_runs

runner = CliRunner()
TEMPLATES = ("datatype_score", "top5_genetic")


def question(i: int, template: str, prefix: str = "q") -> Question:
    """A minimal category question."""
    return Question(
        id=f"{prefix}-{template}-{i}",
        template=template,
        params={},
        prompt=f"question {i}",
        answer="A",
        answer_type="category",
        release="26.12",
        meta={"entities": [], "popularity_tercile": "low"},
    )


def questions(n: int = 3, prefix: str = "q") -> list[Question]:
    """``n`` questions per template."""
    return [question(i, t, prefix) for t in TEMPLATES for i in range(n)]


def record(q: Question, model: str, condition: str, **kw: Any) -> QuestionRecord:
    """A correct record of ``q``."""
    fields: dict[str, Any] = {
        "question_id": q.id,
        "template": q.template,
        "answer_type": q.answer_type,
        "popularity_tercile": "low",
        "condition": condition,
        "model_id": model,
        "answer": "A",
        "confidence": 0.9,
        "correct": True,
        "score": 1.0,
        "prompt_tokens": 100,
        "completion_tokens": 10,
    }
    fields.update(kw)
    return QuestionRecord(**fields)


def meta(
    split: str, model: str, condition: str, bench: Path | None, n: int, **kw: Any
) -> dict[str, Any]:
    """``run.json`` as written by ``evaluate`` (hashes when ``bench`` given)."""
    data: dict[str, Any] = {
        "run_id": f"{split}__{condition}__{model}",
        "model": {"id": model},
        "condition": condition,
        "split": split,
        "limit": None,
        "n_questions": n,
        "finished_at": "2026-12-14T00:00:00+00:00",
        "totals": {"done": n},
    }
    if bench is not None:
        data["benchmark"] = {
            "version": "v1",
            f"{split}.jsonl": sha256_file(bench / f"{split}.jsonl"),
            MANIFEST_NAME: sha256_file(bench / MANIFEST_NAME),
        }
    data.update(kw)
    return data


def make_run(
    qs: list[Question],
    model: str = "m",
    condition: str = "rag",
    split: str = "test",
    bench: Path | None = None,
    run_id: str | None = None,
    **kw: Any,
) -> Run:
    """An in-memory run answering ``qs``."""
    data = meta(split, model, condition, bench, len(qs), **kw)
    if run_id:
        data["run_id"] = run_id
    recs = [record(q, model, condition) for q in qs]
    return Run(run_id=data["run_id"], meta=data, records=recs)


def write_run(root: Path, run: Run) -> Path:
    """Write ``run`` as a run directory."""
    run_dir = root / run.run_id
    run_dir.mkdir(parents=True)
    (run_dir / RUN_NAME).write_text(json.dumps(run.meta))
    (run_dir / RECORDS_NAME).write_text(
        "".join(r.model_dump_json() + "\n" for r in run.records)
    )
    return run_dir


@pytest.fixture
def bench(tmp_path: Path) -> Path:
    directory = tmp_path / "bench"
    directory.mkdir()
    split = {"dev": questions(2, "d"), "test": questions(3)}
    write_benchmark(split, directory, {"seed": 0})
    return directory


QS = questions(3)


def test_complete_runs_pass(bench: Path) -> None:
    runs = [make_run(QS, condition=c, bench=bench) for c in ("rag", "agent")]
    summary = validate_runs(runs, QS, benchmark_dir=bench)
    assert summary.split == "test" and summary.n_questions == 6
    assert summary.per_template == {"datatype_score": 3, "top5_genetic": 3}
    assert summary.conditions == ["rag", "agent"] and summary.complete
    matrix = [("m", "rag"), ("m", "agent")]
    validate_runs(runs, QS, benchmark_dir=bench, expected_matrix=matrix)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda r: r.records.pop(), "missing"),
        (lambda r: r.records.append(r.records[0]), "duplicate question ids"),
        (
            lambda r: r.records.append(record(question(9, "top5_genetic"), "m", "rag")),
            "not in the split",
        ),
        (
            lambda r: r.records.__setitem__(
                0, r.records[0].model_copy(update={"template": "top5_genetic"})
            ),
            "template",
        ),
        (
            lambda r: r.records.__setitem__(
                0, r.records[0].model_copy(update={"model_id": "other"})
            ),
            "answered by 'other'",
        ),
        (
            lambda r: r.records.__setitem__(
                0, r.records[0].model_copy(update={"condition": "agent"})
            ),
            "condition 'agent'",
        ),
        (lambda r: r.meta.update(finished_at=None), "not finished"),
        (lambda r: r.meta.update(limit=2), "--limit"),
        (lambda r: r.meta.update(n_questions=5), "n_questions"),
        (lambda r: r.meta["totals"].update(done=5), "totals.done"),
    ],
)
def test_bad_run_fails(change: Any, match: str) -> None:
    run = make_run(QS)
    change(run)
    with pytest.raises(RunValidationError, match=match):
        validate_runs([run], QS)


def test_run_set_checks(bench: Path) -> None:
    run = make_run(QS)
    with pytest.raises(RunValidationError, match="no runs"):
        validate_runs([], QS)
    with pytest.raises(RunValidationError, match="more than once"):
        validate_runs([run, run], QS)
    other = make_run(QS, run_id="other")
    with pytest.raises(RunValidationError, match="analyse one of them"):
        validate_runs([run, other], QS)
    repeat = make_run(QS, run_id=f"{run.run_id}__repeat1")
    validate_runs([run, repeat], QS)
    dev = make_run(QS, split="dev", condition="agent")
    with pytest.raises(RunValidationError, match="several splits"):
        validate_runs([run, dev], QS)
    with pytest.raises(RunValidationError, match="duplicate question ids"):
        validate_runs([run], [*QS, QS[0]])
    with pytest.raises(RunValidationError, match="missing \\[\\('m', 'agent'\\)\\]"):
        validate_runs([run], QS, expected_matrix=[("m", "rag"), ("m", "agent")])
    with pytest.raises(RunValidationError, match="unexpected"):
        validate_runs([run], QS, expected_matrix=[])


def test_hashes(bench: Path) -> None:
    hashed = make_run(QS, bench=bench)
    bare = make_run(QS, condition="agent")
    with pytest.raises(RunValidationError, match="without benchmark hashes"):
        validate_runs([hashed, bare], QS, benchmark_dir=bench)
    wrong = make_run(QS, condition="agent", bench=bench)
    wrong.meta["benchmark"]["test.jsonl"] = "0" * 64
    with pytest.raises(RunValidationError, match="different benchmark hashes"):
        validate_runs([hashed, wrong], QS, benchmark_dir=bench)
    with pytest.raises(RunValidationError, match="sha256"):
        validate_runs([wrong], QS, benchmark_dir=bench)
    validate_runs([wrong], QS)  # no directory: only consistency across runs


def test_partial_dev_runs() -> None:
    full = make_run(QS, split="dev", condition="rag")
    part = make_run(QS[:2], split="dev", condition="agent", limit=2)
    with pytest.raises(RunValidationError):
        validate_runs([full, part], QS)
    summary = validate_runs([full, part], QS, require_complete=False)
    assert summary.n_questions == 2 and not summary.complete
    bad = make_run(QS[:2], split="dev", condition="llm_only")
    bad.records[0] = bad.records[0].model_copy(update={"model_id": "x"})
    with pytest.raises(RunValidationError, match="answered by"):
        validate_runs([bad], QS, require_complete=False)


def test_cli_analyze_validates(tmp_path: Path, bench: Path) -> None:
    runs_dir = tmp_path / "runs"
    out = tmp_path / "results"
    common = ["--benchmark-dir", str(bench), "--n-boot", "100", "--out-dir", str(out)]
    good = write_run(runs_dir, make_run(QS, condition="rag", bench=bench))
    short = make_run(QS[:-1], condition="agent", bench=bench)
    short.meta.update(n_questions=len(QS))
    partial = write_run(runs_dir, short)
    args = ["analyze", str(good), str(partial), *common]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 2 and "frozen" in result.output
    result = runner.invoke(cli.app, [*args, "--confirm-frozen"])
    assert result.exit_code == 2 and "missing" in result.output
    dev_qs = questions(2, "d")
    dev_a = write_run(
        runs_dir, make_run(dev_qs, split="dev", condition="rag", bench=bench)
    )
    dev_b = write_run(
        runs_dir,
        make_run(dev_qs[:3], split="dev", condition="agent", bench=bench, limit=3),
    )
    result = runner.invoke(cli.app, ["analyze", str(dev_a), str(dev_b), *common])
    assert result.exit_code == 0, result.output
    wrong = make_run(dev_qs, split="dev", condition="llm_only", bench=bench)
    wrong.records[0] = wrong.records[0].model_copy(update={"model_id": "x"})
    result = runner.invoke(
        cli.app, ["analyze", str(write_run(runs_dir, wrong)), *common]
    )
    assert result.exit_code == 2 and "answered by" in result.output


def test_load_run_roundtrip(tmp_path: Path) -> None:
    run = make_run(QS)
    loaded = load_run(write_run(tmp_path, run))
    validate_runs([loaded], QS)


def test_resumed_runs_use_latest_attempt() -> None:
    # Started with --limit 2 on dev, resumed on the full split.
    resumed = make_run(QS, split="dev", limit=2, n_questions=2)
    resumed.meta["history"] = [{"limit": None, "n_questions": len(QS)}]
    assert validate_runs([resumed], QS).n_questions == len(QS)
    # On test, a limit in any attempt fails.
    frozen = make_run(QS, limit=2, n_questions=2)
    frozen.meta["history"] = [{"limit": None, "n_questions": len(QS)}]
    with pytest.raises(RunValidationError, match="--limit 2"):
        validate_runs([frozen], QS)
    dev_later = make_run(QS, split="dev")
    dev_later.meta["history"] = [{"limit": 3, "n_questions": 3}]
    with pytest.raises(RunValidationError, match="--limit 3"):
        validate_runs([dev_later], QS)
    assert not validate_runs([dev_later], QS, require_complete=False).complete
    # Full start, resumed with a limit: the latest attempt is checked too.
    later = make_run(QS)
    later.meta["history"] = [{"limit": 3, "n_questions": 3}]
    with pytest.raises(RunValidationError, match="--limit 3"):
        validate_runs([later], QS)
    stale = make_run(QS, n_questions=2)
    stale.meta["history"] = [{"limit": None, "n_questions": len(QS)}]
    validate_runs([stale], QS)
    stale.meta["history"].append({"limit": None, "n_questions": 5})
    with pytest.raises(RunValidationError, match="n_questions 5"):
        validate_runs([stale], QS)


def test_load_run_does_not_repair(tmp_path: Path) -> None:
    run_dir = write_run(tmp_path, make_run(QS))
    path = run_dir / RECORDS_NAME
    path.write_text(path.read_text() + '{"question_id": "trunc')
    before = path.read_bytes()
    loaded = load_run(run_dir)
    assert len(loaded.records) == len(QS)
    assert path.read_bytes() == before


def test_unhashed_test_runs_need_hashes_with_benchmark(bench: Path) -> None:
    bare = [make_run(QS, condition=c) for c in ("rag", "agent")]
    with pytest.raises(RunValidationError, match="without benchmark hashes"):
        validate_runs(bare, QS, benchmark_dir=bench)
    validate_runs(bare, QS)  # no directory to check against
    dev = [make_run(QS, split="dev", condition=c) for c in ("rag", "agent")]
    validate_runs(dev, QS, benchmark_dir=bench)  # dev reporting unchanged


def test_paired_partial_runs() -> None:
    a = make_run(QS[:2], split="dev", condition="rag", limit=2)
    b = make_run(QS[1:3], split="dev", condition="agent", limit=2)
    validate_runs([a, b], QS, require_complete=False)
    with pytest.raises(RunValidationError, match="different question sets"):
        validate_runs([a, b], QS, require_complete=False, require_paired=True)
    empty = [make_run([], split="dev", condition=c, limit=1) for c in ("rag", "agent")]
    with pytest.raises(RunValidationError, match="no question"):
        validate_runs(empty, QS, require_complete=False, require_paired=True)


@pytest.mark.parametrize("command", ["report", "errors"])
def test_cli_report_and_errors_validate_test(
    tmp_path: Path, bench: Path, command: str
) -> None:
    runs_dir = tmp_path / "runs"
    out = tmp_path / "results"
    common = ["--benchmark-dir", str(bench), "--out-dir", str(out)]
    good = write_run(runs_dir, make_run(QS, condition="rag", bench=bench))
    result = runner.invoke(cli.app, [command, str(good), *common])
    assert result.exit_code == 2 and "frozen" in result.output
    result = runner.invoke(cli.app, [command, str(good), *common, "--confirm-frozen"])
    assert result.exit_code == 0, result.output
    short = write_run(runs_dir, make_run(QS[:-1], condition="agent", bench=bench))
    args = [command, str(short), *common, "--confirm-frozen"]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 2 and "missing" in result.output
    bare = write_run(runs_dir, make_run(QS, condition="llm_only"))
    args = [command, str(bare), *common, "--confirm-frozen"]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 2 and "without benchmark hashes" in result.output
    wrong = make_run(QS, model="m2", condition="rag", bench=bench)
    wrong.records[0] = wrong.records[0].model_copy(update={"model_id": "x"})
    args = [command, str(write_run(runs_dir, wrong)), *common, "--confirm-frozen"]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 2 and "answered by" in result.output


def test_cli_dev_report_unchanged(tmp_path: Path) -> None:
    run = make_run(QS[:2], split="dev", limit=2)
    run.records[0] = run.records[0].model_copy(update={"template": "top5_genetic"})
    path = write_run(tmp_path / "runs", run)
    out = tmp_path / "results"
    result = runner.invoke(cli.app, ["report", str(path), "--out-dir", str(out)])
    assert result.exit_code == 0, result.output
