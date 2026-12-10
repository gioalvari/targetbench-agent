"""Tests for question generation."""

from pathlib import Path

import pytest

from targetbench.questions import (
    MIN_GAP_COMPARE,
    TEMPLATES,
    TERCILES,
    TOOL_PATHS,
    Question,
    QuestionGenerator,
    Thresholds,
    entity_keys,
    read_questions,
    write_questions,
)
from targetbench.scoring import score_answer
from targetbench.store import Store
from targetbench.tools import TargetBenchTools
from tests import synthetic

ELIGIBLE = {synthetic.gene_id(i) for i in range(7, synthetic.N_GENES + 1)} | set(
    synthetic.TAIL
)
# The synthetic store has few datatype pairs per datatype.
SMALL = Thresholds(min_datatype_candidates=5)


@pytest.fixture(scope="module")
def generator(store: Store) -> QuestionGenerator:
    return QuestionGenerator(store, SMALL)


@pytest.fixture(scope="module")
def pools(generator: QuestionGenerator) -> dict[str, list[Question]]:
    return {t: generator.build(t, 20, seed=0) for t in TEMPLATES}


def test_every_template_yields_questions(pools: dict[str, list[Question]]) -> None:
    for template, questions in pools.items():
        assert questions, template
        ids = [q.id for q in questions]
        assert len(set(ids)) == len(ids)
        for q in questions:
            assert q.template == template
            assert q.release == synthetic.RELEASE
            assert q.meta["tool_path"] == list(TOOL_PATHS[template])
            assert q.meta["popularity_tercile"] in TERCILES
            assert entity_keys(q)
            assert q.answer not in q.answer_aliases


def test_generate_counts_and_order(generator: QuestionGenerator) -> None:
    questions = generator.generate(8, seed=0)
    assert [q.template for q in questions] == list(TEMPLATES)


def test_deterministic_and_seed_sensitive(store: Store) -> None:
    gen = QuestionGenerator(store, SMALL)
    first = [q.model_dump() for q in gen.generate(9, seed=3)]
    assert first == [q.model_dump() for q in gen.generate(9, seed=3)]
    assert first != [q.model_dump() for q in gen.generate(9, seed=4)]


def test_answers_match_tools(
    pools: dict[str, list[Question]], tools: TargetBenchTools
) -> None:
    """The tools reproduce the answers of the original three templates."""
    for q in pools["datatype_score"] + pools["top5_genetic"] + pools["compare_overall"]:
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


def test_long_tail_sampling(pools: dict[str, list[Question]]) -> None:
    measurement = synthetic.disease_id(synthetic.N_DISEASES)
    for q in [q for qs in pools.values() for q in qs]:
        assert q.params.get("disease_id") not in {synthetic.disease_id(1), measurement}
        if "target_id" in q.params:
            assert q.params["target_id"] in ELIGIBLE
        if q.template == "compare_overall":
            assert set(q.params["target_ids"]) <= ELIGIBLE
            assert q.answer in q.params["options"]


def test_gwas_lead(
    pools: dict[str, list[Question]], generator: QuestionGenerator
) -> None:
    (q,) = pools["gwas_lead_l2g_gene"]
    assert q.params["study_id"] == synthetic.GWAS_STUDY_3
    assert q.answer == "TAIL1"
    assert "Roe R et al., PMID 333" in q.prompt
    assert synthetic.TAIL[0] in q.answer_aliases
    assert {e["kind"] for e in q.meta["entities"]} == {"disease", "study", "target"}
    # GCST0004 has its two most significant loci tied.
    assert generator.skips["gwas_lead_l2g_gene"]["min_p_value_tied"] >= 1


def test_depmap_top_tissue(
    pools: dict[str, list[Question]], generator: QuestionGenerator
) -> None:
    answers = {q.params["target_symbol"]: q.answer for q in pools["depmap_top_tissue"]}
    # skin has only two lines, so TAIL1's most negative tissue is blood.
    assert answers == {"TAIL1": "blood", "TAIL4": "lung"}
    skips = generator.skips["depmap_top_tissue"]
    assert skips["pan_essential"] == skips["no_negative_mean"] >= 1
    assert skips["margin_below_min"] >= 1


def test_perturb_templates(
    pools: dict[str, list[Question]], generator: QuestionGenerator
) -> None:
    neighbors = {
        q.params["target_symbol"]: q.answer for q in pools["perturb_top_neighbor"]
    }
    assert neighbors["TAIL1"] == "TAIL2"
    assert "TAIL4" not in neighbors  # too few DE genes
    assert generator.skips["perturb_top_neighbor"]["few_de_genes"] >= 1
    signs = pools["perturb_effect_sign"]
    assert {q.answer for q in signs} == {"increase", "decrease"}
    for q in signs:
        assert q.meta["balance"] == q.answer
        assert q.params["readout_id"] != q.params["target_id"]
        assert abs(q.params["z"]) >= 2
        assert ("increase" if q.params["z"] > 0 else "decrease") == q.answer
        assert "up" in q.answer_aliases or "down" in q.answer_aliases


def test_multihop(
    pools: dict[str, list[Question]], generator: QuestionGenerator
) -> None:
    (q,) = pools["multihop_gwas_essential"]
    assert q.params["disease_id"] == synthetic.TAIL_DISEASES[0]
    assert q.params["options"] == synthetic.TAIL_SYMBOLS[:5]
    assert q.answer == "TAIL2"
    roles = [e["role"] for e in q.meta["entities"]]
    assert roles.count("option") == 4
    assert roles.count("answer") == 1
    # Tail disease B has TAIL6 (not screened) among its five genes.
    assert generator.skips["multihop_gwas_essential"]["gene_not_screened"] >= 1


def test_aliases_name_only_the_answer(pools: dict[str, list[Question]]) -> None:
    for q in pools["compare_overall"]:
        assert f"{q.answer}-ALIAS" in q.answer_aliases
        assert f"OLD{q.answer}" in q.answer_aliases
        assert score_answer(q, f"old{q.answer}").correct
        loser = next(o for o in q.params["options"] if o != q.answer)
        assert not score_answer(q, loser).correct


def test_popularity_cutpoints(generator: QuestionGenerator) -> None:
    cuts = generator.popularity_cutpoints()
    assert set(cuts) == {"target", "disease", "gwas"}
    for low, high in cuts.values():
        assert low <= high


def test_small_datatypes_are_not_sampled(store: Store) -> None:
    gen = QuestionGenerator(store)
    assert gen.build("datatype_score", 3, seed=0) == []
    assert any(k.startswith("datatype_too_few") for k in gen.skips["datatype_score"])


def test_unknown_template(store: Store) -> None:
    with pytest.raises(ValueError, match="Unknown templates"):
        QuestionGenerator(store).generate(3, 0, templates=["nope"])
    with pytest.raises(ValueError, match="Unknown templates"):
        QuestionGenerator(store).build("nope", 3, 0)


def test_shortfall_is_logged(store: Store) -> None:
    made = QuestionGenerator(store).generate(50, 0, templates=["top5_genetic"])
    assert 0 < len(made) < 50


def test_roundtrip(pools: dict[str, list[Question]], tmp_path: Path) -> None:
    questions = [q for qs in pools.values() for q in qs]
    path = write_questions(questions, tmp_path / "q" / "dev.jsonl")
    assert read_questions(path) == questions
