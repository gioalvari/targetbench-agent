"""Tests for the rag condition of the harness and the retrieval diagnostics."""

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from targetbench import cli
from targetbench.questions import TEMPLATES, Question, QuestionGenerator, Thresholds
from targetbench.rag import cards as rc
from targetbench.rag import index as ri
from targetbench.rag.diagnostics import evidence_recall, requirements
from targetbench.store import Store
from tests.test_rag import HashEmbedder

runner = CliRunner()


@pytest.fixture(scope="module")
def cards(store: Store) -> list[rc.Card]:
    return rc.build_cards(store)


@pytest.fixture(scope="module")
def rag_dir(cards: list[rc.Card], tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("rag")
    rc.write_cards(cards, directory / rc.CARDS_NAME)
    ri.build_index(directory, HashEmbedder())
    return directory


# ---------------------------------------------------------------- diagnostics


@pytest.fixture(scope="module")
def questions(store: Store) -> list[Question]:
    generator = QuestionGenerator(store, Thresholds(min_datatype_candidates=5))
    return [q for t in TEMPLATES for q in generator.build(t, 3, seed=0)]


def test_evidence_recall_on_full_corpus(
    questions: list[Question], cards: list[rc.Card]
) -> None:
    assert {q.template for q in questions} == set(TEMPLATES)
    corpus = [(c["kind"], c["entity_ids"], c["text"]) for c in cards]
    for question in questions:
        assert requirements(question), question.template
        assert evidence_recall(question, corpus) == (1.0, True), question.id
        assert evidence_recall(question, []) == (0.0, False)
    multihop = next(q for q in questions if q.template == "multihop_gwas_essential")
    assert len(requirements(multihop)) == 6
    l2g = [c for c in corpus if c[0] == "disease_l2g"]
    fraction, hit = evidence_recall(multihop, l2g) or (0.0, True)
    assert fraction == pytest.approx(1 / 6) and not hit
    other = multihop.model_copy(update={"template": "unknown"})
    assert evidence_recall(other, corpus) is None
    broken = next(q for q in questions if q.template == "gwas_lead_l2g_gene")
    with pytest.raises(ValueError, match="no answer target"):
        requirements(broken.model_copy(update={"meta": {"entities": []}}))


# ---------------------------------------------------------------- RAG runs


def test_run_eval_rag(rag_dir: Path, tmp_path: Path) -> None:
    from targetbench import analysis
    from targetbench import eval as ev
    from tests.test_eval import CONFIG, FakeClient, _correct

    client = FakeClient(_correct)
    embedder = HashEmbedder()
    options = {"index_dir": rag_dir, "embedder": embedder}
    run_dir = ev.run_eval(
        CONFIG,
        "rag",
        "dev",
        limit=8,
        runs_dir=tmp_path,
        client=client,
        condition_options=options,
    )
    assert run_dir.name == "dev__rag__fake"
    records = ev.read_records(run_dir / ev.RECORDS_NAME)
    assert len(records) == 8 and all(r.correct for r in records)
    system, user = client.calls[0]["messages"]
    assert system["content"] == ev.system_prompt("rag")
    assert "Use the context below" in system["content"]
    assert user["content"].startswith("Context:\n[1] ")
    assert "\n\n[10] " in user["content"]
    assert user["content"].rsplit("\n\nQuestion: ", 1)[1] in client.questions
    for record in records:
        assert record.retrieved is not None and len(record.retrieved) == 10
        assert record.retrieval_s is not None and record.retrieval_s >= 0
        assert record.latency_s >= 0.5
        assert record.evidence_hit is not None and record.evidence_recall is not None
    meta = json.loads((run_dir / ev.RUN_NAME).read_text())
    retrieval = meta["condition_settings"]["retrieval"]
    assert retrieval["embedder"]["digest"] == "sha256:mock"
    assert retrieval["n_cards"] > 0 and retrieval["fusion"]["top_k"] == 10
    assert not embedder.closed

    summary = analysis.summarize(analysis.load_run(run_dir))
    assert summary.evidence["all"].n == 8 and summary.retrieval_median is not None
    report = analysis.format_report([analysis.load_run(run_dir)])
    assert "Retrieval diagnostics (RAG, dev only)" in report
    assert "median retrieval" in report

    # Resuming with another index is refused.
    other = tmp_path / "other"
    other.mkdir()
    for path in rag_dir.iterdir():
        (other / path.name).write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="condition_settings"):
        ev.run_eval(
            CONFIG,
            "rag",
            "dev",
            limit=8,
            runs_dir=tmp_path,
            client=client,
            condition_options={"index_dir": other, "embedder": embedder},
        )


def test_rag_retrieval_failure_is_an_error(rag_dir: Path, tmp_path: Path) -> None:
    from targetbench import eval as ev
    from tests.test_eval import CONFIG, FakeClient, _correct

    client = FakeClient(_correct)
    run_dir = ev.run_eval(
        CONFIG,
        "rag",
        "dev",
        limit=2,
        runs_dir=tmp_path,
        client=client,
        condition_options={
            "index_dir": rag_dir,
            "embedder": HashEmbedder(fail_after=0),
        },
    )
    records = ev.read_records(run_dir / ev.RECORDS_NAME)
    assert client.calls == []
    assert all(r.error and "retrieval failed" in r.error for r in records)
    assert all(r.retries == 5 and r.retrieved is None for r in records)


def test_cli_run_rag(
    rag_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from targetbench import eval as ev
    from tests.test_eval import ROOT, FakeClient, _correct

    monkeypatch.chdir(ROOT)
    client = FakeClient(_correct)
    monkeypatch.setattr(ev, "make_client", lambda config: client)
    created: list[HashEmbedder] = []

    def factory(built: dict[str, Any]) -> HashEmbedder:
        created.append(HashEmbedder(built["model"]))
        return created[-1]

    monkeypatch.setattr(ri, "default_embedder", factory)
    runs = tmp_path / "runs"
    args = ["run", "--model", "qwen3.5-9b", "--condition", "rag", "--limit", "3"]
    result = runner.invoke(
        cli.app, [*args, "--runs-dir", str(runs), "--rag-dir", str(rag_dir)]
    )
    assert result.exit_code == 0, result.output
    assert (runs / "dev__rag__qwen3.5-9b" / ev.RECORDS_NAME).exists()
    assert created and created[0].closed and client.closed
    result = runner.invoke(
        cli.app, [*args, "--runs-dir", str(runs), "--rag-dir", str(tmp_path / "none")]
    )
    assert result.exit_code == 2 and "build-index" in result.output
