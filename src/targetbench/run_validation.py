"""Consistency checks on run records before final analysis and figures.

One shared gate for ``tbench analyze`` and ``scripts/make_figures.py``: the
runs must belong to one split, answer the expected question ids exactly once,
match the question templates and their own model and condition, and (when
recorded) carry the benchmark hashes of the split they are analysed against.
Final (complete) checks also require every run to be finished and every run
to cover the same, full set of question ids, so paired comparisons pair the
same questions in every arm.

Partial dev runs (``--limit``) stay reportable: ``require_complete=False``
keeps the identity checks and drops the completeness ones.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from targetbench.analysis import Run
from targetbench.benchmark import FROZEN_SPLIT, MANIFEST_NAME, sha256_file
from targetbench.questions import Question

REPEAT_RE = re.compile(r"__repeat\d+$")
MAX_LISTED = 5


class RunValidationError(ValueError):
    """Runs fail the consistency checks."""


class RunSetSummary(BaseModel):
    """What a validated set of runs holds, for labels and file names.

    Attributes
    ----------
    split : str
        Split of every run.
    n_questions : int
        Questions per run (the paired set size when complete).
    per_template : dict[str, int]
        Questions per template in the paired set.
    models, conditions : list[str]
        Model ids and conditions, in first-seen order.
    complete : bool
        Every run answered the full split.
    """

    split: str
    n_questions: int
    per_template: dict[str, int]
    models: list[str]
    conditions: list[str]
    complete: bool


def _listed(items: Iterable[str]) -> str:
    values = sorted(items)
    more = len(values) - MAX_LISTED
    head = ", ".join(values[:MAX_LISTED])
    return f"{head} (+{more} more)" if more > 0 else head


def model_id(run: Run) -> str:
    """Model id recorded in ``run.json``."""
    return str((run.meta.get("model") or {}).get("id", ""))


def condition_of(run: Run) -> str:
    """Condition recorded in ``run.json``."""
    return str(run.meta.get("condition", ""))


def current_attempt(run: Run) -> dict[str, Any]:
    """``limit`` and ``n_questions`` of the latest invocation of a run.

    A resumed run keeps the first invocation's values at the top level of
    ``run.json`` and appends each resume to ``history``; the last entry holds
    the values in force when the run was last written.
    """
    history = run.meta.get("history") or []
    source = history[-1] if history else run.meta
    return {k: source[k] for k in ("limit", "n_questions") if k in source}


def _check_hashes(runs: Sequence[Run], split: str, benchmark_dir: Path | None) -> None:
    recorded = [r for r in runs if r.meta.get("benchmark")]
    if not recorded:
        if benchmark_dir is not None and split == FROZEN_SPLIT:
            raise RunValidationError(
                "test runs without benchmark hashes: cannot check them against "
                f"{benchmark_dir}"
            )
        return
    if len(recorded) != len(runs):
        missing = [r.run_id for r in runs if not r.meta.get("benchmark")]
        raise RunValidationError(f"runs without benchmark hashes: {_listed(missing)}")
    keys = (f"{split}.jsonl", MANIFEST_NAME, "version")
    seen = {tuple(str(r.meta["benchmark"].get(k)) for k in keys) for r in runs}
    if len(seen) != 1:
        raise RunValidationError(
            f"runs recorded different benchmark hashes for {split}: {sorted(seen)}"
        )
    if benchmark_dir is None:
        return
    for name in keys[:2]:
        actual = sha256_file(benchmark_dir / name)
        expected = str(runs[0].meta["benchmark"].get(name))
        if actual != expected:
            raise RunValidationError(
                f"runs recorded {name} sha256 {expected[:12]}..., "
                f"{benchmark_dir / name} has {actual[:12]}..."
            )


def _check_run(run: Run, by_id: dict[str, Question], complete: bool) -> set[str]:
    ids = [r.question_id for r in run.records]
    dups = [q for q, n in Counter(ids).items() if n > 1]
    if dups:
        raise RunValidationError(
            f"{run.run_id}: duplicate question ids {_listed(dups)}"
        )
    unknown = set(ids) - set(by_id)
    if unknown:
        raise RunValidationError(
            f"{run.run_id}: question ids not in the split {_listed(unknown)}"
        )
    model, condition = model_id(run), condition_of(run)
    for rec in run.records:
        expected = by_id[rec.question_id].template
        if rec.template != expected:
            raise RunValidationError(
                f"{run.run_id}: {rec.question_id} has template {rec.template!r}, "
                f"the split says {expected!r}"
            )
        if rec.model_id != model:
            raise RunValidationError(
                f"{run.run_id}: {rec.question_id} answered by {rec.model_id!r}, "
                f"run.json says {model!r}"
            )
        if rec.condition != condition:
            raise RunValidationError(
                f"{run.run_id}: {rec.question_id} has condition "
                f"{rec.condition!r}, run.json says {condition!r}"
            )
    if complete:
        missing = set(by_id) - set(ids)
        if missing:
            raise RunValidationError(
                f"{run.run_id}: {len(missing)} of {len(by_id)} questions "
                f"missing: {_listed(missing)}"
            )
        meta = run.meta
        if "finished_at" in meta and not meta["finished_at"]:
            raise RunValidationError(f"{run.run_id}: run not finished")
        current = current_attempt(run)
        # Test never allows --limit in any attempt; a dev run started with a
        # limit and resumed on the full split counts by its latest attempt.
        limits = (
            [meta.get("limit")] + [a.get("limit") for a in meta.get("history") or []]
            if meta.get("split") == FROZEN_SPLIT
            else [current.get("limit")]
        )
        used = [x for x in limits if x is not None]
        if used:
            raise RunValidationError(f"{run.run_id}: run used --limit {used[0]}")
        if "n_questions" in current and current["n_questions"] != len(by_id):
            raise RunValidationError(
                f"{run.run_id}: n_questions {current['n_questions']}, "
                f"split has {len(by_id)}"
            )
        done = (meta.get("totals") or {}).get("done")
        if done is not None and done != len(ids):
            raise RunValidationError(
                f"{run.run_id}: totals.done {done} but {len(ids)} records"
            )
    return set(ids)


def validate_runs(
    runs: Sequence[Run],
    questions: Sequence[Question],
    *,
    benchmark_dir: Path | None = None,
    require_complete: bool = True,
    expected_matrix: Iterable[tuple[str, str]] | None = None,
    require_paired: bool = False,
) -> RunSetSummary:
    """Check runs against their split before analysis or figures.

    Parameters
    ----------
    runs : Sequence[Run]
        Runs of one split (``__repeatN`` copies allowed).
    questions : Sequence[Question]
        Questions of that split, loaded through ``load_split`` (which keeps
        the frozen-test guard).
    benchmark_dir : Path, optional
        Benchmark directory; when given, recorded hashes must match its files.
    require_complete : bool, default True
        Every run answers every question exactly once, is finished, and all
        runs share the same question set (paired arms).
    expected_matrix : iterable of (model, condition), optional
        Exact set of non-repeat (model, condition) runs required.
    require_paired : bool, default False
        Every run holds the same, non-empty set of question ids, also when
        ``require_complete`` is False (partial figures).

    Returns
    -------
    RunSetSummary
        Split, counts, models and conditions.

    Raises
    ------
    RunValidationError
        Any check fails.
    """
    if not runs:
        raise RunValidationError("no runs")
    splits = {str(r.meta.get("split", "")) for r in runs}
    if len(splits) != 1:
        raise RunValidationError(f"runs of several splits {sorted(splits)}")
    split = splits.pop()
    run_ids = [r.run_id for r in runs]
    dup_ids = [i for i, n in Counter(run_ids).items() if n > 1]
    if dup_ids:
        raise RunValidationError(f"run passed more than once: {_listed(dup_ids)}")
    by_id = {q.id: q for q in questions}
    if len(by_id) != len(questions):
        raise RunValidationError(f"the {split} split has duplicate question ids")
    _check_hashes(runs, split, benchmark_dir)
    slots: dict[tuple[str, str], str] = {}
    for run in runs:
        if REPEAT_RE.search(run.run_id):
            continue
        key = (model_id(run), condition_of(run))
        if key in slots:
            raise RunValidationError(
                f"{slots[key]} and {run.run_id} are both {key[0]} {key[1]}; "
                "analyse one of them"
            )
        slots[key] = run.run_id
    if expected_matrix is not None:
        expected = set(expected_matrix)
        missing, extra = expected - set(slots), set(slots) - expected
        if missing or extra:
            raise RunValidationError(
                f"expected runs {sorted(expected)}; missing {sorted(missing)}, "
                f"unexpected {sorted(extra)}"
            )
    id_sets = {run.run_id: _check_run(run, by_id, require_complete) for run in runs}
    shared = set.intersection(*id_sets.values())
    if (require_complete or require_paired) and any(
        s != shared for s in id_sets.values()
    ):
        differing = [i for i, s in id_sets.items() if s != shared]
        raise RunValidationError(
            f"runs answered different question sets: {_listed(differing)}"
        )
    if require_paired and not shared:
        raise RunValidationError("runs hold no question")
    per_template = Counter(by_id[q].template for q in shared)
    return RunSetSummary(
        split=split,
        n_questions=len(shared),
        per_template=dict(per_template),
        models=list(dict.fromkeys(model_id(r) for r in runs)),
        conditions=list(dict.fromkeys(condition_of(r) for r in runs)),
        complete=require_complete,
    )
