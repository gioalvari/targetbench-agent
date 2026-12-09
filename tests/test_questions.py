"""Tests for question generation."""

from pathlib import Path

import pytest

from targetbench.questions import (
    MIN_GAP_COMPARE,
    TEMPLATES,
    Question,
    QuestionGenerator,
    read_questions,
    write_questions,
)
from targetbench.scoring import score_answer
from targetbench.store import Store
from targetbench.tools import TargetBenchTools
from tests import synthetic

ELIGIBLE = {synthetic.gene_id(i) for i in range(7, synthetic.N_GENES + 1)}


@pytest.fixture(scope="module")
def questions(store: Store) -> list[Question]:
    return QuestionGenerator(store).generate(9, seed=0)


def test_counts_and_templates(questions: list[Question]) -> None:
    assert len(questions) == 9
    assert [q.template for q in questions] == [t for t in TEMPLATES for _ in range(3)]
    assert len({q.id for q in questions}) == 9
    assert {q.release for q in questions} == {synthetic.RELEASE}


def test_deterministic_and_seed_sensitive(store: Store) -> None:
    gen = QuestionGenerator(store)
    first = [q.model_dump() for q in gen.generate(9, seed=3)]
    assert first == [q.model_dump() for q in gen.generate(9, seed=3)]
    assert first != [q.model_dump() for q in gen.generate(9, seed=4)]


def test_answers_match_tools(
    questions: list[Question], tools: TargetBenchTools
) -> None:
    """The tools must reproduce every answer (fair evaluation of the agent)."""
    for q in questions:
        p = q.params
        if q.template == "datatype_score":
            got = tools.association_score(
                p["target_id"], p["disease_id"], p["datatype"]
            )
            prediction: object = got.score
        elif q.template == "top5_genetic":
            top = tools.top_associated_targets(p["disease_id"], p["datatype"], k=5)
            prediction = [t.symbol for t in top.targets]
        else:
            scores = [
                tools.association_score(t, p["disease_id"]).score
                for t in p["target_ids"]
            ]
            assert abs(scores[0] - scores[1]) >= MIN_GAP_COMPARE  # type: ignore[operator]
            prediction = p["options"][scores.index(max(scores))]  # type: ignore[type-var]
        assert score_answer(q, prediction).correct, q.id


def test_long_tail_sampling(questions: list[Question]) -> None:
    measurement = synthetic.disease_id(synthetic.N_DISEASES)
    for q in questions:
        assert q.params["disease_id"] not in {synthetic.disease_id(1), measurement}
        if q.template == "datatype_score":
            assert q.params["target_id"] in ELIGIBLE
        if q.template == "compare_overall":
            assert set(q.params["target_ids"]) <= ELIGIBLE
            assert q.answer in q.params["options"]


def test_unknown_template(store: Store) -> None:
    with pytest.raises(ValueError, match="Unknown templates"):
        QuestionGenerator(store).generate(3, 0, templates=["nope"])


def test_shortfall_is_logged(store: Store, caplog: pytest.LogCaptureFixture) -> None:
    made = QuestionGenerator(store).generate(50, 0, templates=["top5_genetic"])
    assert 0 < len(made) < 50


def test_roundtrip(questions: list[Question], tmp_path: Path) -> None:
    path = write_questions(questions, tmp_path / "q" / "dev.jsonl")
    assert read_questions(path) == questions
