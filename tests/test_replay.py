"""Tests for the score-level replay archive (generated data only)."""

import json
import random
import shutil
from pathlib import Path
from typing import Any

import pytest

from targetbench.analysis import Run
from targetbench.eval import QuestionRecord
from targetbench.questions import TEMPLATES
from targetbench.replay import (
    CONDITIONS,
    CSV_NAME,
    HEADER,
    MANIFEST_NAME,
    ReplayError,
    ReplayRow,
    load_replay,
    render_csv,
    rows_from_runs,
    write_replay,
)

MODELS = ("model-a", "model-b.1")
SHA = "a" * 64
COMMIT = "b" * 40
REPO_REPLAY = Path(__file__).resolve().parents[1] / "docs/replay"


def _template(item: int) -> str:
    return TEMPLATES[(item - 1) % len(TEMPLATES)]


def _rows(seed: int = 0) -> list[ReplayRow]:
    rng = random.Random(seed)
    rows = []
    for model in MODELS:
        for condition in CONDITIONS:
            for item in range(1, 401):
                rag = condition == "rag"
                rows.append(
                    ReplayRow(
                        model=model,
                        condition=condition,
                        item=item,
                        template=_template(item),
                        correct=rng.random() < 0.5,
                        confidence=None if item == 7 else rng.random(),
                        prompt_tokens=rng.randrange(1000),
                        completion_tokens=rng.randrange(100),
                        evidence_hit=(rng.random() < 0.5) if rag else None,
                        evidence_recall=rng.random() if rag else None,
                    )
                )
    return rows


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    directory = tmp_path / "replay"
    write_replay(_rows(), directory, SHA, COMMIT)
    return directory


def test_roundtrip_is_exact_and_deterministic(archive: Path, tmp_path: Path) -> None:
    rows = load_replay(archive)
    assert sorted(rows, key=lambda r: (r.model, r.item)) == sorted(
        _rows(), key=lambda r: (r.model, r.item)
    )
    assert set(rows) == set(_rows())  # frozen rows are hashable
    other = tmp_path / "again"
    write_replay(list(reversed(_rows())), other, SHA, COMMIT)
    for name in (CSV_NAME, MANIFEST_NAME):
        assert (archive / name).read_bytes() == (other / name).read_bytes()
    data = (archive / CSV_NAME).read_bytes()
    assert data.split(b"\n", 1)[0].decode() == ",".join(HEADER)
    assert b"\r" not in data
    manifest = json.loads((archive / MANIFEST_NAME).read_text())
    assert manifest["counts"]["rag_rows"] == 800
    assert "host" not in json.dumps(manifest)


def test_rows_are_immutable_and_strict() -> None:
    row = _rows()[0]
    with pytest.raises(Exception, match="frozen"):
        row.correct = True  # type: ignore[misc]
    base = row.model_dump()
    bad: list[dict[str, Any]] = [
        {"template": "not_a_template"},
        {"condition": "oracle"},
        {"item": 0},
        {"item": 401},
        {"confidence": 1.5},
        {"confidence": float("nan")},
        {"prompt_tokens": -1},
        {"correct": 1},
        {"evidence_hit": True},
        {"model": "Has Space"},
    ]
    for change in bad:
        with pytest.raises(ValueError):
            ReplayRow(**{**base, **change})
    rag = next(r for r in _rows() if r.condition == "rag").model_dump()
    with pytest.raises(ValueError, match="RAG rows need"):
        ReplayRow(**{**rag, "evidence_recall": None})


def _tamper_csv(archive: Path, old: bytes, new: bytes, rehash: bool) -> None:
    path = archive / CSV_NAME
    data = path.read_bytes()
    assert old in data
    data = data.replace(old, new, 1)
    path.write_bytes(data)
    if rehash:
        import hashlib

        manifest = json.loads((archive / MANIFEST_NAME).read_text())
        manifest["csv"]["sha256"] = hashlib.sha256(data).hexdigest()
        manifest["csv"]["bytes"] = len(data)
        (archive / MANIFEST_NAME).write_text(json.dumps(manifest))


def test_tampered_csv_fails_hash(archive: Path) -> None:
    _tamper_csv(archive, b",1,", b",0,", rehash=False)
    with pytest.raises(ReplayError, match="SHA-256"):
        load_replay(archive)


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        (b"model-a,llm_only,2,", b"model-a,llm_only,1,", "canonical|duplicate"),
        (b",llm_only,1,datatype_score,", b",llm_only,1,top5_genetic,", "templates"),
        (b"\n", b"\r\n", "LF"),
        (b"evidence_recall\n", b"evidence_recall,extra\n", "header"),
    ],
)
def test_rehashed_tampering_still_fails(
    archive: Path, old: bytes, new: bytes, match: str
) -> None:
    _tamper_csv(archive, old, new, rehash=True)
    with pytest.raises(ReplayError, match=match):
        load_replay(archive)


def test_non_canonical_float_rejected(archive: Path) -> None:
    data = (archive / CSV_NAME).read_bytes().decode()
    line = next(row for row in data.splitlines()[1:] if ",0." in row)
    value = line.split(",")[5]
    _tamper_csv(archive, value.encode(), (value + "0").encode(), rehash=True)
    with pytest.raises(ReplayError, match="non-canonical"):
        load_replay(archive)


def test_manifest_tampering(archive: Path) -> None:
    path = archive / MANIFEST_NAME
    original = json.loads(path.read_text())
    for change in (
        {"host": "x"},
        {"code_commit": "c" * 40, "schema_version": 2},
    ):
        path.write_text(json.dumps({**original, **change}))
        with pytest.raises(ReplayError):
            load_replay(archive)
    counts = {**original["counts"], "rag_rows": 801}
    path.write_text(json.dumps({**original, "counts": counts}))
    with pytest.raises(ReplayError, match="does not match"):
        load_replay(archive)
    (archive / MANIFEST_NAME).unlink()
    with pytest.raises(ReplayError):
        load_replay(archive)


@pytest.mark.parametrize(
    "drop",
    [
        lambda r: r.model == "model-a" and r.condition == "agent" and r.item == 5,
        lambda r: r.condition == "rag" and r.model == "model-b.1",
        lambda r: r.template == TEMPLATES[0] and r.item == 1,
    ],
)
def test_design_violations(tmp_path: Path, drop: Any) -> None:
    rows = [r for r in _rows() if not drop(r)]
    with pytest.raises(ReplayError):
        write_replay(rows, tmp_path / "x", SHA, COMMIT)


def test_extra_model_and_duplicate_rejected(tmp_path: Path) -> None:
    rows = _rows()
    with pytest.raises(ReplayError, match="duplicate"):
        write_replay([*rows, rows[0]], tmp_path / "x", SHA, COMMIT)
    extra = rows[0].model_copy(update={"model": "model-c"})
    with pytest.raises(ReplayError, match="models"):
        write_replay([*rows, extra], tmp_path / "y", SHA, COMMIT)


def test_bad_digests_rejected(tmp_path: Path) -> None:
    with pytest.raises(ReplayError, match="digest"):
        write_replay(_rows(), tmp_path / "x", "zz", COMMIT)
    with pytest.raises(ReplayError, match="commit"):
        write_replay(_rows(), tmp_path / "y", SHA, "short")


def test_full_precision_preserved() -> None:
    row = _rows()[0].model_copy(update={"confidence": 0.1 + 0.2})
    assert "0.30000000000000004" in render_csv([row]).decode()


def _run(model: str, condition: str, ids: list[str]) -> Run:
    rag = condition == "rag"
    records = [
        QuestionRecord(
            question_id=qid,
            template=_template(i + 1),
            answer_type="x",
            condition=condition,
            model_id=model,
            reply="secret reply text",
            correct=i % 2 == 0,
            confidence=0.25,
            prompt_tokens=10,
            completion_tokens=2,
            evidence_hit=True if rag else None,
            evidence_recall=0.5 if rag else None,
        )
        for i, qid in enumerate(ids)
    ]
    meta = {"model": {"id": model}, "condition": condition, "host": {"p": "x"}}
    return Run(run_id=f"test__{condition}__{model}", meta=meta, records=records)


def test_rows_from_runs_pseudonymises(tmp_path: Path) -> None:
    ids = [f"q-{i:04d}" for i in range(400)]
    shuffled = ids[:]
    random.Random(1).shuffle(shuffled)
    runs = [_run(m, c, shuffled) for m in MODELS for c in CONDITIONS]
    rows = rows_from_runs(runs)
    assert len(rows) == 2400
    # Item numbers follow the sorted question ids, not record order.
    first = next(r for r in rows if r.item == 1)
    assert first.template == _template(shuffled.index("q-0000") + 1)
    write_replay(rows, tmp_path / "r", SHA, COMMIT)
    text = (tmp_path / "r" / CSV_NAME).read_text()
    text += (tmp_path / "r" / MANIFEST_NAME).read_text()
    for leak in ("q-0", "secret", "host", "test__"):
        assert leak not in text


def test_rows_from_runs_rejects_missing_rag_evidence() -> None:
    ids = [f"q{i}" for i in range(400)]
    runs = [_run(m, c, ids) for m in MODELS for c in CONDITIONS]
    runs[1].records[0].evidence_hit = None
    with pytest.raises(ReplayError):
        rows_from_runs(runs)


def test_committed_archive_loads(tmp_path: Path) -> None:
    if not (REPO_REPLAY / MANIFEST_NAME).exists():
        pytest.skip("no committed archive")
    rows = load_replay(REPO_REPLAY)
    assert len(rows) == 2400
    assert sum(r.condition == "rag" for r in rows) == 800
    copy = tmp_path / "copy"
    shutil.copytree(REPO_REPLAY, copy)
    _tamper_csv(copy, b",1,", b",0,", rehash=False)
    with pytest.raises(ReplayError):
        load_replay(copy)
