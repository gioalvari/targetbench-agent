"""Tests for the answerability check."""

from typing import Any

from targetbench.questions import TEMPLATES, Question, QuestionGenerator, Thresholds
from targetbench.store import Store
from targetbench.tools import TargetBenchTools
from targetbench.verify import verify_question, verify_questions


def _pool(store: Store) -> list[Question]:
    gen = QuestionGenerator(store, Thresholds(min_datatype_candidates=5))
    return [q for t in TEMPLATES for q in gen.build(t, 5, seed=1)]


def test_every_answer_is_rederived(store: Store, tools: TargetBenchTools) -> None:
    questions = _pool(store)
    assert {q.template for q in questions} == set(TEMPLATES)
    results = verify_questions(questions, tools)
    assert [r.message for r in results if not r.ok] == []
    for question, result in zip(questions, results, strict=True):
        assert set(result.tools_called) == set(question.meta["tool_path"])


def _first(store: Store, template: str) -> Question:
    return next(q for q in _pool(store) if q.template == template)


def test_answer_mismatch(store: Store, tools: TargetBenchTools) -> None:
    question = _first(store, "depmap_top_tissue")
    wrong = question.model_copy(update={"answer": "skin"})
    result = verify_question(wrong, tools)
    assert not result.ok
    assert result.message == "answer mismatch"
    assert result.derived == question.answer


def test_tool_path_mismatch(store: Store, tools: TargetBenchTools) -> None:
    question = _first(store, "multihop_gwas_essential")
    meta: dict[str, Any] = {**question.meta, "tool_path": ["l2g_top_genes"]}
    result = verify_question(question.model_copy(update={"meta": meta}), tools)
    assert not result.ok
    assert "tool path mismatch" in result.message


def test_tool_errors_and_unknown_template(
    store: Store, tools: TargetBenchTools
) -> None:
    question = _first(store, "perturb_effect_sign")
    params = {**question.params, "target_id": "NOPE"}
    result = verify_question(question.model_copy(update={"params": params}), tools)
    assert not result.ok
    assert "NotFoundError" in result.message
    unknown = verify_question(question.model_copy(update={"template": "x"}), tools)
    assert unknown.message == "no verifier"


def test_missing_entries_derive_none(store: Store, tools: TargetBenchTools) -> None:
    cases = {
        "gwas_lead_l2g_gene": {"study_id": "GCST_NONE"},
        "perturb_effect_sign": {"readout_id": "ENSG00000000000"},
        "depmap_top_tissue": {"min_cell_lines": 1000},
        "multihop_gwas_essential": {"k": 6},
        "compare_overall": {"target_ids": ["GENE9", "GENE12"]},
    }
    for template, change in cases.items():
        question = _first(store, template)
        params = {**question.params, **change}
        result = verify_question(question.model_copy(update={"params": params}), tools)
        assert not result.ok, template
        assert result.derived is None, template
