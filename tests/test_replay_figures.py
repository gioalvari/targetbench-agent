"""Tests for scripts/replay.py: replay rows -> figures, CSVs, data.js, H1."""

from __future__ import annotations

import importlib.util
import json
import random
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import ModuleType

import pytest

from targetbench import analysis as an

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def _module(name: str) -> ModuleType:
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rp = _module("replay")
mf = rp.mf


@dataclass(frozen=True)
class Row:
    """Stand-in for ``targetbench.replay.ReplayRow`` (same fields)."""

    model: str
    condition: str
    item: int
    template: str
    correct: bool
    confidence: float | None
    prompt_tokens: int
    completion_tokens: int
    evidence_hit: bool | None = None
    evidence_recall: float | None = None


PER_TEMPLATE = 3
ACC = {"llm_only": 0.2, "rag": 0.6, "agent": 0.9}


def synthetic_rows(seed: int = 0) -> list[Row]:
    """Six runs over 8 templates x PER_TEMPLATE items, deterministic."""
    rng = random.Random(seed)
    rows: list[Row] = []
    items = [t for t in mf.TEMPLATES for _ in range(PER_TEMPLATE)]
    for model in mf.MODELS:
        for cond in mf.CONDITIONS:
            for i, template in enumerate(items, start=1):
                ok = rng.random() < ACC[cond]
                rag = cond == "rag"
                rows.append(
                    Row(
                        model=model,
                        condition=cond,
                        item=i,
                        template=template,
                        correct=ok,
                        confidence=None if i % 7 == 0 else rng.choice((0.3, 0.9)),
                        prompt_tokens=100 * (1 + mf.CONDITIONS.index(cond)),
                        completion_tokens=10,
                        evidence_hit=(i % 2 == 0) if rag else None,
                        evidence_recall=(i % 3) / 2 if rag else None,
                    )
                )
    return rows


def test_outputs_and_data_js(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = synthetic_rows()
    rng = random.Random(1)
    shuffled = rows[:]
    rng.shuffle(shuffled)  # input order must not matter
    monkeypatch.setattr(rp, "load_rows", lambda directory: shuffled)
    out = tmp_path / "out"
    rp.main(["--input", str(tmp_path / "unused"), "--out-dir", str(out)])
    stems = (
        "accuracy_by_condition",
        "accuracy_by_template",
        "rag_evidence",
        "reliability_qwen4",
        "cost_accuracy",
    )
    for stem in stems:
        assert (out / f"{stem}.png").exists() and (out / f"{stem}.svg").exists()
    n = len(mf.TEMPLATES) * PER_TEMPLATE
    svg = (out / "accuracy_by_condition.svg").read_text()
    assert f"Test split, {n} questions per run" in svg
    assert (
        f"n = {PER_TEMPLATE} per cell" in (out / "accuracy_by_template.svg").read_text()
    )

    text = (out / "data.js").read_text()
    match = re.fullmatch(r"window\.TARGETBENCH = (.*);\n", text, re.S)
    assert match
    data = json.loads(match.group(1))
    assert data["schema"] == 1 and len(data["rows"]) == 54
    first = data["rows"][0]
    assert list(first) == list(rp.SUMMARY_FIELDS)
    order = [(r["model"], r["condition"], r["template"]) for r in data["rows"]]
    assert order == [
        (m, c, t)
        for m in mf.MODELS
        for c in mf.CONDITIONS
        for t in (*mf.TEMPLATES, "all")
    ]
    for row in data["rows"]:
        group = [
            r
            for r in rows
            if (r.model, r.condition) == (row["model"], row["condition"])
            and row["template"] in ("all", r.template)
        ]
        k = sum(r.correct for r in group)
        conf = [0.5 if r.confidence is None else r.confidence for r in group]
        outcomes = [r.correct for r in group]
        assert row["n"] == len(group) and row["correct"] == k
        assert row["accuracy"] == k / len(group)
        assert (row["ci_low"], row["ci_high"]) == pytest.approx(
            an.wilson(k, len(group))
        )
        assert row["brier"] == pytest.approx(an.brier(conf, outcomes))
        assert row["ece"] == pytest.approx(an.ece(conf, outcomes))
        tokens = sum(r.prompt_tokens + r.completion_tokens for r in group)
        assert row["tokens"] == tokens
        assert row["tokens_per_correct"] == (tokens / k if k else None)
        if row["condition"] == "rag":
            assert row["evidence_hits"] == sum(bool(r.evidence_hit) for r in group)
            recall = [r.evidence_recall or 0.0 for r in group]
            assert row["evidence_recall"] == pytest.approx(sum(recall) / len(recall))
        else:
            assert row["evidence_hits"] is None and row["evidence_recall"] is None
    summary = (out / "summary.csv").read_text().splitlines()
    assert summary[0] == ",".join(rp.SUMMARY_FIELDS) and len(summary) == 55
    h1 = (out / "h1_test.csv").read_text().splitlines()
    assert len(h1) == 5 and h1[0].startswith("model,test,pairs")


def test_data_js_rejects_nan() -> None:
    with pytest.raises(ValueError):
        rp.data_js([{"accuracy": float("nan")}])


def test_zero_correct_tokens_per_correct_null() -> None:
    row = Row("m", "agent", 1, "datatype_score", False, None, 5, 5)
    summary = rp.summary_row("m", "agent", "all", [row])
    assert summary["tokens_per_correct"] is None and summary["correct"] == 0


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda rows: rows[1:], "exactly once"),
        (lambda rows: [*rows, rows[0]], "exactly once"),
        (lambda rows: [replace(rows[0], item=999), *rows[1:]], "exactly once"),
        (
            lambda rows: [
                r for r in rows if r.condition != "agent" or r.model != "qwen3.5-9b"
            ],
            "expected exactly",
        ),
        (lambda rows: [*rows, replace(rows[0], model="other")], "expected exactly"),
        (
            lambda rows: [
                replace(r, template="top5_genetic")
                if (r.model, r.condition, r.item) == ("qwen4-35b-a3b", "agent", 1)
                else r
                for r in rows
            ],
            "templates differ",
        ),
        (lambda rows: [replace(rows[0], evidence_hit=True), *rows[1:]], "outside RAG"),
    ],
)
def test_group_rows_rejects(change: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        rp.group_rows(change(synthetic_rows()))  # type: ignore[operator]


def test_main_reports_bad_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rp, "load_rows", lambda directory: synthetic_rows()[1:])
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        rp.main(["--out-dir", str(out)])
    assert exc.value.code == 2 and not out.exists()


# ------------------------------------------------- published references


RUNS = ROOT / "runs"
PUBLISHED = ROOT / "docs" / "results"


def _rows_from_runs() -> list[Row]:
    """Test fixture: replay-shaped rows from the local test runs (read-only)."""
    rows: list[Row] = []
    order: dict[str, int] | None = None
    for model in mf.MODELS:
        for cond in mf.CONDITIONS:
            run = an.load_run(RUNS / f"test__{cond}__{model}")
            if order is None:
                order = {r.question_id: i for i, r in enumerate(run.records, 1)}
            for r in run.records:
                rows.append(
                    Row(
                        model=model,
                        condition=cond,
                        item=order[r.question_id],
                        template=r.template,
                        correct=bool(r.correct),
                        confidence=r.confidence,
                        prompt_tokens=r.prompt_tokens,
                        completion_tokens=r.completion_tokens,
                    )
                )
    return rows


needs_runs = pytest.mark.skipif(
    not all(
        (RUNS / f"test__{c}__{m}" / "records.jsonl").exists()
        for m in mf.MODELS
        for c in mf.CONDITIONS
    ),
    reason="local test runs not available",
)


@needs_runs
def test_matches_published_results(tmp_path: Path) -> None:
    runs = rp.group_rows(_rows_from_runs())
    path = tmp_path / "accuracy_by_template_test.csv"
    mf.write_rows_csv(mf.per_template_rows(runs), path)
    assert (
        path.read_bytes() == (PUBLISHED / "accuracy_by_template_test.csv").read_bytes()
    )
    published = (PUBLISHED / "analysis_test.md").read_text()
    for row in rp.h1_rows(runs):
        line = (
            f"| {row['model']} | {row['test']} | {row['pairs']} | "
            f"{row['accuracy_better']:.0%} vs {row['accuracy_worse']:.0%} | "
            f"{row['only_better']} / {row['only_worse']} | "
        )
        assert line in published, line
        p, p_holm = row["p_one_sided"], row["p_holm"]
        tail = f"| {p:.1e} | {row['method']} | {p_holm:.1e} | yes |"
        assert tail in published, tail


REPLAY = ROOT / "docs" / "replay"


@pytest.mark.skipif(
    not (REPLAY / "scores.csv").exists()
    or importlib.util.find_spec("targetbench.replay") is None,
    reason="published replay records or reader not available",
)
def test_published_replay_reproduces_results(tmp_path: Path) -> None:
    rp.main(["--input", str(REPLAY), "--out-dir", str(tmp_path)])
    csv = "accuracy_by_template_test.csv"
    assert (tmp_path / csv).read_bytes() == (PUBLISHED / csv).read_bytes()
    text = (tmp_path / "data.js").read_text()
    data = json.loads(text.removeprefix("window.TARGETBENCH = ").removesuffix(";\n"))
    assert len(data["rows"]) == 54
    assert sum(r["n"] for r in data["rows"] if r["template"] == "all") == 2400
