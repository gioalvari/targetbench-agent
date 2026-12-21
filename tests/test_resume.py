"""Resume and no-op semantics of ``run_eval`` (fake client, no network)."""

import json
from pathlib import Path

import pytest

from targetbench import eval as ev
from tests.test_eval import CONFIG, FakeClient, _correct

RUN = "dev__llm_only__fake"


@pytest.fixture(autouse=True)
def _code(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    state: dict[str, object] = {"commit": "c1", "dirty": False, "sha": "s1"}
    monkeypatch.setattr(ev, "git_state", lambda: (state["commit"], state["dirty"]))
    monkeypatch.setattr(ev, "code_fingerprint", lambda: state["sha"])
    return state


class OtherBackend(FakeClient):
    def model_info(self) -> dict[str, object]:
        return {"digest": "d2"}


LLAMA = {
    "backend": "llama-server",
    "version": "9860 (fdb1db877)",
    "sha256": "a" * 64,
    "flags": ("--ctx-size", "32768"),
    "load_s": 1.28,
}


class LlamaClient(FakeClient):
    info: dict[str, object] = LLAMA

    def model_info(self) -> dict[str, object]:
        return dict(self.info)


def _files(run_dir: Path) -> tuple[bytes, bytes]:
    return (run_dir / ev.RUN_NAME).read_bytes(), (
        run_dir / ev.RECORDS_NAME
    ).read_bytes()


def _partial(tmp_path: Path) -> Path:
    ev.run_eval(
        CONFIG,
        "llm_only",
        "dev",
        limit=4,
        runs_dir=tmp_path,
        client=FakeClient(_correct),
    )
    return tmp_path / RUN


def test_completed_run_is_byte_identical_noop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _code: dict[str, object]
) -> None:
    run_dir = _partial(tmp_path)
    before = _files(run_dir)

    def no_client(config: object) -> None:
        raise AssertionError("client must not be built")

    monkeypatch.setattr(ev, "make_client", no_client)
    _code["commit"] = "c2"  # code changes do not matter when nothing runs
    ev.run_eval(CONFIG, "llm_only", "dev", limit=4, runs_dir=tmp_path)
    assert _files(run_dir) == before


def test_resume_rejects_changed_backend(tmp_path: Path) -> None:
    run_dir = _partial(tmp_path)
    before = _files(run_dir)
    client = OtherBackend(_correct)
    with pytest.raises(ValueError, match="different backend"):
        ev.run_eval(CONFIG, "llm_only", "dev", runs_dir=tmp_path, client=client)
    assert client.calls == [] and _files(run_dir) == before


@pytest.mark.parametrize(
    ("key", "value"), [("commit", "c2"), ("dirty", True), ("sha", "s2")]
)
def test_resume_rejects_changed_code(
    tmp_path: Path, _code: dict[str, object], key: str, value: object
) -> None:
    run_dir = _partial(tmp_path)
    before = _files(run_dir)
    _code[key] = value
    client = FakeClient(_correct)
    with pytest.raises(ValueError, match="different code"):
        ev.run_eval(CONFIG, "llm_only", "dev", runs_dir=tmp_path, client=client)
    assert client.calls == [] and _files(run_dir) == before


def test_resume_keeps_initial_provenance(tmp_path: Path) -> None:
    run_dir = _partial(tmp_path)
    first = json.loads((run_dir / ev.RUN_NAME).read_text())
    path = run_dir / ev.RECORDS_NAME
    path.write_bytes(path.read_bytes() + b'{"question_id": "tr')
    client = FakeClient(_correct)
    ev.run_eval(CONFIG, "llm_only", "dev", limit=8, runs_dir=tmp_path, client=client)
    meta = json.loads((run_dir / ev.RUN_NAME).read_text())
    assert len(client.calls) == 4
    for key in ("started_at", "limit", "n_questions", "backend", "git_commit"):
        assert meta[key] == first[key]
    assert meta["limit"] == 4 and meta["totals"]["done"] == 8
    assert [h["limit"] for h in meta["history"]] == [8]
    assert len(meta["resumed_at"]) == 1 and meta["finished_at"]
    assert path.read_bytes().endswith(b"\n")
    ids = [r.question_id for r in ev.read_records(path)]
    assert len(ids) == len(set(ids)) == 8


def test_rejects_duplicate_and_foreign_ids(tmp_path: Path) -> None:
    run_dir = _partial(tmp_path)
    path = run_dir / ev.RECORDS_NAME
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines) + lines[0])
    with pytest.raises(ValueError, match="duplicate"):
        ev.run_eval(
            CONFIG, "llm_only", "dev", runs_dir=tmp_path, client=FakeClient(_correct)
        )
    row = json.loads(lines[0])
    row["question_id"] = "not-a-question"
    path.write_text("".join(lines) + json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="not in the split"):
        ev.run_eval(
            CONFIG, "llm_only", "dev", runs_dir=tmp_path, client=FakeClient(_correct)
        )


def test_reads_v1_run_json(tmp_path: Path, _code: dict[str, object]) -> None:
    run_dir = _partial(tmp_path)
    meta = json.loads((run_dir / ev.RUN_NAME).read_text())
    del meta["code_sha256"]
    meta["finished_at"] = None
    (run_dir / ev.RUN_NAME).write_text(json.dumps(meta))
    ev.run_eval(
        CONFIG,
        "llm_only",
        "dev",
        limit=6,
        runs_dir=tmp_path,
        client=FakeClient(_correct),
    )
    assert json.loads((run_dir / ev.RUN_NAME).read_text())["totals"]["done"] == 6
    _code["dirty"] = True
    meta["git_dirty"] = True
    meta["finished_at"] = None
    (run_dir / ev.RUN_NAME).write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="code_sha256"):
        ev.run_eval(
            CONFIG, "llm_only", "dev", runs_dir=tmp_path, client=FakeClient(_correct)
        )


def _llama_partial(tmp_path: Path) -> Path:
    ev.run_eval(
        CONFIG,
        "llm_only",
        "dev",
        limit=4,
        runs_dir=tmp_path,
        client=LlamaClient(_correct),
    )
    return tmp_path / RUN


def test_resume_ignores_load_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = _llama_partial(tmp_path)
    client = LlamaClient(_correct)
    client.info = {**LLAMA, "flags": ["--ctx-size", "32768"], "load_s": 27.5}
    monkeypatch.setattr(ev, "make_client", lambda config: client)
    ev.run_eval(CONFIG, "llm_only", "dev", limit=8, runs_dir=tmp_path)
    meta = json.loads((run_dir / ev.RUN_NAME).read_text())
    assert meta["backend"]["load_s"] == 1.28 and meta["totals"]["done"] == 8
    assert meta["history"][0]["backend"]["load_s"] == 27.5
    assert client.closed and len(client.calls) == 4


@pytest.mark.parametrize(
    "change", [{"version": "13197 (3118aeab4)"}, {"sha256": "b" * 64}]
)
def test_resume_rejects_backend_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, object]
) -> None:
    run_dir = _llama_partial(tmp_path)
    before = _files(run_dir)
    client = LlamaClient(_correct)
    client.info = {**LLAMA, **change}
    monkeypatch.setattr(ev, "make_client", lambda config: client)
    with pytest.raises(ValueError, match="different backend"):
        ev.run_eval(CONFIG, "llm_only", "dev", runs_dir=tmp_path)
    assert client.closed and client.calls == [] and _files(run_dir) == before


@pytest.mark.parametrize("fail_on", [1, 2])
def test_owned_client_closed_on_save_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_on: int
) -> None:
    client = FakeClient(_correct)
    monkeypatch.setattr(ev, "make_client", lambda config: client)
    real = Path.replace
    count = {"n": 0}

    def flaky(self: Path, target: Path) -> Path:
        count["n"] += 1
        if count["n"] == fail_on:
            raise OSError("disk full")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", flaky)
    with pytest.raises(OSError, match="disk full"):
        ev.run_eval(CONFIG, "llm_only", "dev", limit=2, runs_dir=tmp_path)
    assert client.closed


def test_tail_repair_truncates_suffix_only(tmp_path: Path) -> None:
    run_dir = _partial(tmp_path)
    path = run_dir / ev.RECORDS_NAME
    good = path.read_bytes()
    path.write_bytes(good + b'{"question_id": "tr')
    inode = path.stat().st_ino
    assert len(ev.read_records(path)) == 4
    assert path.read_bytes() == good and path.stat().st_ino == inode
