"""Tests for the pre-registered hypothesis tests (PROTOCOL.md A6)."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

from targetbench import analysis as an
from targetbench import cli
from targetbench import hypotheses as hy
from targetbench.benchmark import MANIFEST_NAME, sha256_file, write_benchmark
from targetbench.eval import RECORDS_NAME, RUN_NAME, QuestionRecord
from targetbench.llm import NominalPrice
from targetbench.questions import Question
from targetbench.rag.cards import CARDS_NAME, write_cards
from targetbench.rag.diagnostics import load_cards
from targetbench.rag.index import HybridRetriever, RetrievedCard
from targetbench.trace import AgentTurn

runner = CliRunner()
TEMPLATES = (
    "datatype_score",
    "compare_overall",
    "depmap_top_tissue",
    "perturb_effect_sign",
    "multihop_gwas_essential",
)


def _question(i: int, template: str) -> Question:
    params: dict[str, Any] = {}
    aliases: list[str] = []
    answer: Any
    answer_type = "category"
    tolerance = None
    if template == "datatype_score":
        answer, answer_type, tolerance = 0.1 * (i % 5), "number", 0.01
    elif template == "compare_overall":
        params["options"] = ["AAA", "BBB"]
        answer = "BBB" if i % 4 else "AAA"
    elif template == "depmap_top_tissue":
        answer = "testis" if i % 3 else "liver"
    elif template == "perturb_effect_sign":
        answer = "increase" if i % 2 else "decrease"
        aliases = ["up"] if i % 2 else ["down"]
    else:
        params["options"] = ["G1", "G2", "G3", "G4", "G5"]
        answer = "G1" if i % 2 else "G3"
    return Question(
        id=f"{template}-{i}",
        template=template,
        params=params,
        prompt=f"question {i}",
        answer=answer,
        answer_type=answer_type,  # type: ignore[arg-type]
        tolerance=tolerance,
        release="26.12",
        answer_aliases=aliases,
        meta={
            "entities": [
                {"kind": "target", "id": f"E{i % 7}", "role": "query"},
                {"kind": "target", "id": "X", "role": "answer"},
            ],
            "popularity_tercile": ("low", "mid", "high")[i % 3],
        },
    )


QUESTIONS = [_question(i, t) for t in TEMPLATES for i in range(12)]
# Per-condition share of correct answers by template (deterministic).
ACCURACY = {
    "llm_only": {t: 0.2 for t in TEMPLATES},
    "rag": {**{t: 0.6 for t in TEMPLATES}, "multihop_gwas_essential": 0.1},
    "agent": {t: 0.95 for t in TEMPLATES},
}


def _records(condition: str, flip: bool = False) -> list[QuestionRecord]:
    records = []
    for q in QUESTIONS:
        i = int(q.id.rsplit("-", 1)[1])
        correct = i < round(12 * ACCURACY[condition][q.template])
        if flip and i == 0:
            correct = not correct
        turns = None
        if condition == "agent":
            turns = [
                AgentTurn(
                    turn=0, with_tools=True, prompt_tokens=100, completion_tokens=10
                ),
                AgentTurn(
                    turn=1, with_tools=True, prompt_tokens=150, completion_tokens=5
                ),
            ]
        records.append(
            QuestionRecord(
                question_id=q.id,
                template=q.template,
                answer_type=q.answer_type,
                popularity_tercile=q.meta["popularity_tercile"],
                condition=condition,
                model_id="m",
                reply="x" if not flip or i else "y",
                parse_ok=i != 11,
                answer="a" if correct else "b",
                confidence=None if i in (10, 11) else (0.9 if correct else 0.6),
                correct=correct,
                score=float(correct),
                prompt_tokens=250 if turns else 100,
                completion_tokens=15 if turns else 10,
                latency_s=2.0,
                turns=turns,
                evidence_hit=(i % 2 == 0) if condition == "rag" else None,
            )
        )
    return records


def _hashes(bench: Path, split: str) -> dict[str, str]:
    """Benchmark hashes as ``run_eval`` records them."""
    return {
        "version": "v1",
        f"{split}.jsonl": sha256_file(bench / f"{split}.jsonl"),
        MANIFEST_NAME: sha256_file(bench / MANIFEST_NAME),
    }


def _write(
    root: Path,
    run_id: str,
    condition: str,
    split: str = "dev",
    model: str = "m",
    flip: bool = False,
    price: bool = True,
    bench: Path | None = None,
) -> Path:
    run_dir = root / run_id
    run_dir.mkdir(parents=True)
    meta: dict[str, Any] = {
        "run_id": run_id,
        "model": {"id": model, "provider": "llama_server"},
        "condition": condition,
        "split": split,
    }
    if bench is not None:
        meta["benchmark"] = _hashes(bench, split)
    if price:
        meta["model"]["nominal_price"] = {
            "input_usd_per_mtok": 1.0,
            "output_usd_per_mtok": 2.0,
        }
    (run_dir / RUN_NAME).write_text(json.dumps(meta))
    (run_dir / RECORDS_NAME).write_text(
        "".join(r.model_dump_json() + "\n" for r in _records(condition, flip))
    )
    return run_dir


def _runs(tmp_path: Path, split: str = "dev") -> list[an.Run]:
    return [
        an.load_run(_write(tmp_path, f"{split}__{c}__m", c, split))
        for c in ("llm_only", "rag", "agent")
    ]


# ---------------------------------------------------------------- statistics


def test_mcnemar_one_sided() -> None:
    assert hy.mcnemar_one_sided(0, 0) == (1.0, "exact")
    assert hy.mcnemar_one_sided(0, 5) == (pytest.approx(1 / 32), "exact")
    assert hy.mcnemar_one_sided(5, 0) == (1.0, "exact")
    assert hy.mcnemar_one_sided(3, 3)[0] == pytest.approx(42 / 64)
    p, method = hy.mcnemar_one_sided(10, 30)
    assert method == "normal_cc"
    # Half of the two-sided chi-square p-value of the pre-registered test.
    assert p == pytest.approx(an.mcnemar(10, 30)[0] / 2)
    assert hy.mcnemar_one_sided(30, 10)[0] > 0.5


def test_bootstrap_result() -> None:
    result = hy.bootstrap_result(0.5, np.array([0.4, 0.5, 0.6, 1.2, np.nan]))
    assert result.n_boot == 4 and result.low < 0.5 < result.high
    # Only 1.2 - 0.5 >= 0.5: p = (1 + 1) / (4 + 1).
    assert result.p_one_sided == pytest.approx(2 / 5)
    assert hy.bootstrap_result(0.0, np.zeros(9)).p_one_sided == 1.0
    assert hy.bootstrap_result(1.0, np.ones(9)).p_one_sided == pytest.approx(1 / 10)
    assert hy.bootstrap_result(1.0, np.ones(3), test=False).p_one_sided is None
    empty = hy.bootstrap_result(math.nan, np.array([]))
    assert empty.n_boot == 0 and math.isnan(empty.low) and empty.p_one_sided is None


def test_stratified_indices() -> None:
    strata = list("aabbbc")
    idx = hy.stratified_indices(strata, n_boot=200, seed=1)
    assert idx.shape == (200, 6)
    labels = np.array(strata)
    assert (labels[idx] == labels[None, :]).all()
    assert (idx == hy.stratified_indices(strata, n_boot=200, seed=1)).all()
    assert (idx[:, 5] == 5).all()


def test_paired_and_cluster_tests() -> None:
    worse = [0, 0, 1, 0, 0, 1, 0, 0]
    better = [1, 1, 1, 0, 1, 1, 1, 0]
    result = hy.paired_mean_test(worse, better, list("aabbaabb"), n_boot=2000)
    assert result.estimate == pytest.approx(0.5)
    assert result.p_one_sided is not None and result.p_one_sided < 0.05
    same = hy.paired_mean_test(worse, worse, list("aabbaabb"), n_boot=100)
    assert same.estimate == 0 and same.p_one_sided == 1.0
    clustered = hy.cluster_mean_test([1, 1, 1, 0], ["x", "x", "x", "y"], n_boot=500)
    assert clustered.estimate == pytest.approx(0.75)
    assert 0 <= clustered.low <= clustered.high <= 1


def test_gap_statistics() -> None:
    templates = np.array(["m", "m", "a", "a", "b", "b"], dtype=object)
    diffs = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    ident = np.arange(6)[None, :]
    assert hy.gap_difference(diffs, templates, ident, focus="m")[0] == pytest.approx(
        1 - (0.5 + 0.0) / 2
    )
    assert math.isnan(hy.gap_difference(diffs, templates, ident, focus="z")[0])
    terciles = np.array(["low", "high", "low", "high", "low", "mid"], dtype=object)
    # m: 1 - 1 = 0 (w 0.5); a: 0 - 1 = -1 (w 0.5); b has no high tercile.
    value = hy.tercile_gap_difference(diffs, templates, terciles, ident)[0]
    assert value == pytest.approx(-0.5)
    none = np.array(["mid"] * 6, dtype=object)
    assert math.isnan(hy.tercile_gap_difference(diffs, templates, none, ident)[0])


def test_calibration_metrics() -> None:
    conf = [0.9, 0.9, 1.0, 1.0, 0.15, 0.15, 0.55]
    correct = [True, False, True, True, False, False, True]
    c = np.array([conf])
    y = np.array([correct], dtype=float)
    assert hy.ece_rows(c, y)[0] == pytest.approx(an.ece(conf, correct))
    assert hy.brier_rows(c, y)[0] == pytest.approx(an.brier(conf, correct))
    assert hy.auroc([0.9, 0.8, 0.2], [True, True, False]) == 1.0
    assert hy.auroc([0.1, 0.8], [True, False]) == 0.0
    assert hy.auroc([0.5, 0.5], [True, False]) == 0.5
    assert math.isnan(hy.auroc([0.5], [True]))
    area, excess = hy.aurc([0.9, 0.8, 0.2], [True, True, False])
    assert area == pytest.approx((0 + 0 + 1 / 3) / 3) and excess == pytest.approx(0)
    # All tied: errors spread evenly, risk constant at the error rate.
    area, excess = hy.aurc([0.5] * 4, [True, False, True, False])
    assert area == pytest.approx(0.5) and excess > 0
    assert all(math.isnan(v) for v in hy.aurc([], []))
    d = hy.brier_decomposition([0.8] * 5 + [0.2] * 5, [True] * 4 + [False] * 6)
    assert d.brier == pytest.approx(d.reliability - d.resolution + d.uncertainty)
    assert d.residual == pytest.approx(0)
    assert d.uncertainty == pytest.approx(0.24)
    assert math.isnan(hy.brier_decomposition([], []).brier)
    assert hy.confidence_histogram([0.0, 0.05, 0.95, 1.0]) == [2] + [0] * 8 + [2]


def test_calibration_of_records(tmp_path: Path) -> None:
    run = an.load_run(_write(tmp_path, "r", "rag"))
    cal = hy.Calibration.of(run.records)
    assert cal.n == len(QUESTIONS) and sum(cal.histogram) == cal.n
    # i == 11 is unparsed (confidence missing); i == 10 is parsed without one.
    assert cal.parse_failures == len(TEMPLATES)
    assert cal.missing_parsed == len(TEMPLATES)
    assert 0 <= cal.auroc <= 1 and cal.e_aurc >= 0
    assert math.isnan(hy.Calibration.of([]).ece)


# ---------------------------------------------------------------- baselines


def test_majority_and_baselines() -> None:
    majority = hy.majority_answers(QUESTIONS)
    assert majority["datatype_score"] == pytest.approx(0.15)
    assert majority["depmap_top_tissue"] == "testis"
    # 6 / 6 tie between increase and decrease: smallest JSON key wins.
    assert majority["perturb_effect_sign"] == "decrease"
    compare = next(q for q in QUESTIONS if q.template == "compare_overall")
    preds = hy.baseline_predictions(compare, majority)
    assert preds["always first"] == "AAA" and preds["always second"] == "BBB"
    assert hy.uniform_accuracy(compare) == 0.5
    sign = next(q for q in QUESTIONS if q.template == "perturb_effect_sign")
    assert hy.uniform_accuracy(sign) == 0.5 and "always first" not in (
        hy.baseline_predictions(sign, majority)
    )
    multihop = next(q for q in QUESTIONS if q.template == "multihop_gwas_essential")
    assert hy.uniform_accuracy(multihop) == pytest.approx(0.2)
    depmap = next(q for q in QUESTIONS if q.template == "depmap_top_tissue")
    assert hy.uniform_accuracy(depmap) == 0.0
    acc = hy.baseline_accuracy(QUESTIONS, majority)
    assert acc["compare_overall"]["always second"] == pytest.approx(9 / 12)
    assert acc["depmap_top_tissue"]["majority (dev)"] == pytest.approx(8 / 12)
    bar = hy.baseline_bar(acc)
    assert bar["compare_overall"] == pytest.approx(0.75)
    assert hy.chance_corrected(0.875, 0.75) == pytest.approx(0.5)
    assert math.isnan(hy.chance_corrected(1.0, 1.0))
    assert math.isnan(hy.chance_corrected(math.nan, 0.2))


def test_macro_chance_corrected(tmp_path: Path) -> None:
    run = an.load_run(_write(tmp_path, "r", "agent"))
    per, macro = hy.macro_chance_corrected(run.records, {"compare_overall": 1.0})
    assert math.isnan(per["compare_overall"])
    finite = [v for v in per.values() if math.isfinite(v)]
    assert macro == pytest.approx(sum(finite) / len(finite))
    assert math.isnan(hy.macro_chance_corrected([], {})[1])


# ---------------------------------------------------------------- runs


def test_group_runs_and_flips(tmp_path: Path) -> None:
    runs = _runs(tmp_path)
    repeat = an.load_run(_write(tmp_path, "dev__rag__m__repeat1", "rag", flip=True))
    orphan = an.load_run(_write(tmp_path, "zzz__repeat2", "rag"))
    models, repeats = hy.group_runs([*runs, repeat, orphan])
    assert set(models["m"]) == {"llm_only", "rag", "agent"}
    assert [(a.run_id, b.run_id) for a, b in repeats] == [
        ("dev__rag__m", "dev__rag__m__repeat1")
    ]
    flips = hy.flip_rate(runs[1], repeat)
    assert flips.n == len(QUESTIONS)
    assert flips.correct == len(TEMPLATES) and flips.reply == len(TEMPLATES)
    assert flips.answer == len(TEMPLATES)
    dup = an.load_run(_write(tmp_path, "other", "rag"))
    with pytest.raises(ValueError, match="analyse one of them"):
        hy.group_runs([*runs, dup])


def test_primary_entity() -> None:
    assert hy.primary_entity(QUESTIONS[0], "q") == "target:E0"
    assert hy.primary_entity(None, "q") == "q"
    bare = QUESTIONS[0].model_copy(update={"meta": {}})
    assert hy.primary_entity(bare, "q") == "q"


def test_hypothesis_families(tmp_path: Path) -> None:
    runs = _runs(tmp_path)
    models, _ = hy.group_runs(runs)
    by_id = {q.id: q for q in QUESTIONS}
    h1 = hy.mcnemar_family(models, by_id, n_boot=300)
    assert [(t.better, t.worse) for t in h1] == [("agent", "rag"), ("rag", "llm_only")]
    assert all(t.p_holm >= t.p_value for t in h1)
    assert h1[0].only_better > h1[0].only_worse
    covered = hy.mcnemar_family(
        models, by_id, keep=lambda t: t in hy.RAG_COVERED, n_boot=300
    )
    assert covered[0].pairs == 24
    nothing = hy.mcnemar_family(models, by_id, keep=lambda _: False, n_boot=50)
    assert nothing[0].pairs == 0 and math.isnan(nothing[0].accuracy_worse)
    secondary = hy.secondary_family(models, by_id, n_boot=300)
    assert len(secondary) == 6
    assert {t.hypothesis for t in secondary} == {"H2a", "H3"}
    h2a = secondary[0]
    # Agent vs RAG: multihop gap 0.95 - 0.1 rounds to 11/12 - 1/12, others 6/12.
    assert h2a.result.estimate == pytest.approx((11 - 1) / 12 - (11 - 7) / 12)
    assert all(t.p_holm is not None for t in secondary)
    h2b = hy.h2b_tests(models, by_id, n_boot=300)
    assert len(h2b) == 2 and h2b[0].p_holm is None
    s3 = hy.cluster_tests(models, by_id, n_boot=300)
    assert len(s3) == 2 and "7 clusters" in s3[0].metric
    partial = {"m": {"agent": models["m"]["agent"]}}
    assert hy.mcnemar_family(partial, by_id) == []
    assert hy.secondary_family(partial, by_id) == []
    assert hy.h2b_tests(partial, by_id) == []
    assert hy.cluster_tests(partial, by_id) == []
    empty = an.Run(run_id="e", meta={}, records=[])
    with pytest.raises(ValueError, match="share no question"):
        hy.pair_runs(runs[0], empty, by_id)


def test_cost(tmp_path: Path) -> None:
    runs = _runs(tmp_path)
    agent = runs[2].records[0]
    price = NominalPrice(input_usd_per_mtok=1.0, output_usd_per_mtok=2.0)
    assert hy.scenario_cost(agent, price, 1.0, None) == pytest.approx(
        (250 + 2 * 15) / 1e6
    )
    # Turn 1 reuses min(150, 100 + 10) = 110 prompt tokens at 10%.
    assert hy.scenario_cost(agent, price, 1.0, 0.1) == pytest.approx(
        (140 + 11 + 2 * 15) / 1e6
    )
    assert hy.scenario_cost(agent, price, 2.0, None) == pytest.approx(
        2 * (250 + 30) / 1e6
    )
    cost = hy.cost_per_correct(runs[2], n_boot=200)
    correct = sum(r.correct for r in runs[2].records)
    assert cost.tokens.estimate == pytest.approx(265 * len(QUESTIONS) / correct)
    assert cost.tokens.p_one_sided is None
    assert set(cost.usd) == {name for name, _, _ in hy.PRICE_SCENARIOS}
    assert cost.usd["cached"] < cost.usd["list"]
    unpriced = an.load_run(_write(tmp_path, "u", "llm_only", price=False))
    assert hy.cost_per_correct(unpriced, n_boot=50).usd == {}


def test_format_analysis(tmp_path: Path) -> None:
    runs = _runs(tmp_path)
    repeat = an.load_run(_write(tmp_path, "dev__rag__m__repeat1", "rag", flip=True))
    text = hy.format_analysis([*runs, repeat], QUESTIONS, QUESTIONS, n_boot=200)
    for heading in (
        "Dev results are not evidence",
        "## Hypothesis registry",
        "## H1 (confirmatory family)",
        "Family size: 2 tests",
        "## Secondary family",
        "## H2b (exploratory",
        "### S1:",
        "### S2:",
        "### S3:",
        "## RAG evidence recall@10 and accuracy given it",
        "## Trivial baselines",
        "in-sample",
        "## Calibration and discrimination",
        "## H4 (exploratory)",
        "## Determinism",
        "- m: H1",
    ):
        assert heading in text, heading
    assert "## top5_genetic" not in text
    other = an.load_run(_write(tmp_path, "t", "rag", split="test"))
    with pytest.raises(ValueError, match="several splits"):
        hy.format_analysis([*runs, other], QUESTIONS, QUESTIONS, n_boot=50)


def test_top5_section() -> None:
    record = QuestionRecord(
        question_id="q",
        template="top5_genetic",
        answer_type="ranked_list",
        condition="agent",
        model_id="m",
        score=0.6,
    )
    run = an.Run(run_id="r", meta={}, records=[record])
    text = "\n".join(hy._top5_section([run]))
    assert "precision@5" in text and "0.600" in text


# ---------------------------------------------------------------- CLI


def _benchmark(tmp_path: Path) -> Path:
    directory = tmp_path / "bench"
    directory.mkdir()
    write_benchmark({"dev": QUESTIONS, "test": QUESTIONS}, directory, {"seed": 0})
    return directory


def test_cli_analyze(tmp_path: Path) -> None:
    bench = _benchmark(tmp_path)
    paths = [_write(tmp_path / "runs", f"dev__{c}__m", c) for c in ("llm_only", "rag")]
    out = tmp_path / "results"
    args = ["analyze", *map(str, paths), "--out-dir", str(out)]
    args += ["--benchmark-dir", str(bench), "--n-boot", "100"]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert (out / "analysis__dev__llm_only__m+dev__rag__m.md").exists()
    test_paths = [
        _write(
            tmp_path / "runs", f"test__{c}__{'x' * 120}", c, split="test", bench=bench
        )
        for c in ("llm_only", "rag")
    ]
    args = ["analyze", *map(str, test_paths), "--out-dir", str(out)]
    args += ["--benchmark-dir", str(bench), "--n-boot", "100"]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 2 and "frozen" in result.output
    result = runner.invoke(cli.app, [*args, "--confirm-frozen"])
    assert result.exit_code == 0, result.output
    assert list(out.glob("analysis__test__2runs__*.md"))
    mixed = ["analyze", str(paths[0]), str(test_paths[0])]
    result = runner.invoke(cli.app, [*mixed, "--benchmark-dir", str(bench)])
    assert result.exit_code == 2 and "several splits" in result.output
    dup = _write(tmp_path / "runs", "dup", "rag")
    args = ["analyze", str(paths[1]), str(dup), "--benchmark-dir", str(bench)]
    result = runner.invoke(cli.app, [*args, "--out-dir", str(out)])
    assert result.exit_code == 2 and "analyse one of them" in result.output


# ---------------------------------------------------------------- evidence


def _evidence_question(i: int, template: str, answer: str) -> Question:
    params = {"target_id": f"T{i}"}
    if template == "perturb_effect_sign":
        params["readout_id"] = f"R{i}"
    return Question(
        id=f"{template}-{i}",
        template=template,
        params=params,
        prompt=f"question {i}",
        answer=answer,
        answer_type="category",
        release="26.12",
    )


EVIDENCE_QUESTIONS = [
    _evidence_question(1, "depmap_top_tissue", "liver"),
    _evidence_question(2, "depmap_top_tissue", "testis"),
    _evidence_question(3, "perturb_effect_sign", "increase"),
    _evidence_question(4, "perturb_effect_sign", "decrease"),
]


def _corpus_card(card_id: str, ids: list[str], text: str) -> dict[str, Any]:
    kind = card_id.split(":")[0]
    return {
        "card_id": card_id,
        "kind": kind,
        "entity_ids": ids,
        "text": text,
        "release": "26.12",
    }


EVIDENCE_CARDS = [
    _corpus_card("target:T1", ["T1"], "liver"),
    # Wrong tissue: the card of T2 does not hold the answer.
    _corpus_card("target:T2", ["T2"], "liver"),
    _corpus_card("perturbation:T3", ["T3", "R3"], "up"),
    _corpus_card("disease:D", ["D"], "x"),
]
# Retrieved card ids per question (None: retrieval failed) and correctness.
EVIDENCE_RECORDS = {
    "depmap_top_tissue-1": (["disease:D", "target:T1"], True),
    "depmap_top_tissue-2": (["target:T2", "disease:D"], False),
    "perturb_effect_sign-3": (["perturbation:T3"], True),
    "perturb_effect_sign-4": (None, False),
}


def _evidence_run(root: Path, sha: str, bench: Path | None = None) -> Path:
    run_dir = root / "test__rag__m"
    run_dir.mkdir(parents=True)
    meta = {
        "run_id": run_dir.name,
        "model": {"id": "m"},
        "condition": "rag",
        "split": "test",
        "condition_settings": {"retrieval": {"cards_sha256": sha}},
    }
    if bench is not None:
        meta["benchmark"] = _hashes(bench, "test")
    (run_dir / RUN_NAME).write_text(json.dumps(meta))
    records = []
    for q in EVIDENCE_QUESTIONS:
        ids, correct = EVIDENCE_RECORDS[q.id]
        retrieved = None
        if ids is not None:
            retrieved = [
                RetrievedCard(card_id=c, kind=c.split(":")[0], rank=r, score=0.1)
                for r, c in enumerate(ids, 1)
            ]
        records.append(
            QuestionRecord(
                question_id=q.id,
                template=q.template,
                answer_type=q.answer_type,
                condition="rag",
                model_id="m",
                parse_ok=True,
                confidence=0.8,
                correct=correct,
                score=float(correct),
                retrieved=retrieved,
            )
        )
    (run_dir / RECORDS_NAME).write_text(
        "".join(r.model_dump_json() + "\n" for r in records)
    )
    return run_dir


def _no_retrieval(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("retrieval must not run in tbench analyze")


def test_fill_evidence_from_recorded_cards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(HybridRetriever, "__init__", _no_retrieval)
    monkeypatch.setattr(HybridRetriever, "search", _no_retrieval)
    path = tmp_path / "rag" / CARDS_NAME
    sha = write_cards(EVIDENCE_CARDS, path)["cards_sha256"]
    run = an.load_run(_evidence_run(tmp_path / "runs", sha))
    assert all(r.evidence_hit is None for r in run.records)
    ids = hy.evidence_card_ids([run])
    assert ids == {"disease:D", "target:T1", "target:T2", "perturbation:T3"}
    cards = load_cards(path, ids, sha)
    by_id = {q.id: q for q in EVIDENCE_QUESTIONS}
    filled = hy.fill_evidence(run, by_id, cards)
    hits = {r.question_id: (r.evidence_recall, r.evidence_hit) for r in filled.records}
    assert hits == {
        "depmap_top_tissue-1": (1.0, True),
        "depmap_top_tissue-2": (0.0, False),
        "perturb_effect_sign-3": (1.0, True),
        "perturb_effect_sign-4": (None, None),
    }
    assert hy.evidence_card_ids([filled]) == set()
    # Records that already hold their recall (dev) are kept as they are.
    assert hy.fill_evidence(filled, by_id, {}) == filled
    with pytest.raises(ValueError, match="not in the corpus"):
        hy.fill_evidence(run, by_id, {})
    with pytest.raises(ValueError, match="unknown question"):
        hy.fill_evidence(run, {}, cards)
    with pytest.raises(ValueError, match="corpus digest"):
        load_cards(path, ids, "0" * 64)
    with pytest.raises(ValueError, match="cards not in"):
        load_cards(path, {"target:T9"})
    with pytest.raises(ValueError, match="pass the cards"):
        hy.format_analysis([run], EVIDENCE_QUESTIONS, EVIDENCE_QUESTIONS, n_boot=100)
    text = hy.format_analysis(
        [run], EVIDENCE_QUESTIONS, EVIDENCE_QUESTIONS, n_boot=100, cards=cards
    )
    assert "## RAG evidence recall@10 and accuracy given it (descriptive)" in text
    assert "| m | depmap_top_tissue | 1/2 50% (mean 50%) | 1/1 100%" in text
    assert "| m | all | 2/3 67% (mean 67%) | 2/2 100%" in text


def test_cli_analyze_fills_evidence_on_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(HybridRetriever, "__init__", _no_retrieval)
    bench = tmp_path / "bench"
    bench.mkdir()
    split = {"dev": EVIDENCE_QUESTIONS, "test": EVIDENCE_QUESTIONS}
    write_benchmark(split, bench, {"seed": 0})
    rag = tmp_path / "rag"
    sha = write_cards(EVIDENCE_CARDS, rag / CARDS_NAME)["cards_sha256"]
    run_dir = _evidence_run(tmp_path / "runs", sha, bench)
    out = tmp_path / "results"
    args = ["analyze", str(run_dir), "--out-dir", str(out), "--confirm-frozen"]
    args += ["--benchmark-dir", str(bench), "--n-boot", "100"]
    result = runner.invoke(cli.app, [*args, "--rag-dir", str(rag)])
    assert result.exit_code == 0, result.output
    text = (out / "analysis__test__rag__m.md").read_text()
    assert "| m | perturb_effect_sign | 1/1 100% (mean 100%) | 1/1 100%" in text
    result = runner.invoke(cli.app, [*args, "--rag-dir", str(tmp_path / "none")])
    assert result.exit_code == 2 and "not found" in result.output
    other = tmp_path / "other"
    write_cards(EVIDENCE_CARDS[:3], other / CARDS_NAME)
    result = runner.invoke(cli.app, [*args, "--rag-dir", str(other)])
    assert result.exit_code == 2 and "corpus digest" in result.output
