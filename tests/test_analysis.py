"""Tests for run analysis: statistics, summaries and the markdown report."""

import json
import math
from pathlib import Path
from typing import Any

import pytest

from targetbench import analysis as an
from targetbench.eval import RECORDS_NAME, RUN_NAME, QuestionRecord
from targetbench.trace import AgentTurn, ToolStep, duplicate_calls


def test_wilson() -> None:
    low, high = an.wilson(7, 10)
    assert low == pytest.approx(0.3968, abs=1e-4)
    assert high == pytest.approx(0.8922, abs=1e-4)
    assert an.wilson(0, 0) == (0.0, 1.0)
    assert an.wilson(0, 5)[0] == 0.0 and an.wilson(5, 5)[1] == 1.0


def test_mcnemar() -> None:
    assert an.mcnemar_exact(0, 0) == 1.0
    assert an.mcnemar_exact(0, 5) == pytest.approx(2 / 32)
    assert an.mcnemar_exact(3, 3) == 1.0
    assert an.mcnemar(2, 10) == (pytest.approx(an.mcnemar_exact(2, 10)), "exact")
    p, method = an.mcnemar(10, 30)
    assert method == "chi2_cc"
    # (|10 - 30| - 1)^2 / 40 = 9.025 -> p = 0.00266 (chi-square, 1 df).
    assert p == pytest.approx(0.002663, abs=1e-5)


def test_holm() -> None:
    assert an.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert an.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert an.holm([]) == []


def test_brier_ece_quantile() -> None:
    assert an.brier([1.0, 0.0], [True, False]) == 0.0
    assert an.brier([0.5, 0.5], [True, False]) == 0.25
    assert math.isnan(an.brier([], []))
    # Two bins: 0.9 x2 (1 correct) and 1.0 x2 (2 correct) in the last bin
    # together -> acc 0.75, mean conf 0.95; 0.15 bin: acc 0, conf 0.15.
    conf = [0.9, 0.9, 1.0, 1.0, 0.15, 0.15]
    correct = [True, False, True, True, False, False]
    expected = 4 / 6 * abs(0.75 - 0.95) + 2 / 6 * 0.15
    assert an.ece(conf, correct) == pytest.approx(expected)
    assert math.isnan(an.ece([], []))
    assert an.quantile([1, 2, 3, 4], 0.5) == 2.5
    assert an.quantile([5], 0.9) == 5
    assert math.isnan(an.quantile([], 0.5))


def test_paired_bootstrap() -> None:
    a = [0, 0, 1, 0, 0, 1, 0, 0]
    b = [1, 1, 1, 0, 1, 1, 1, 0]
    result = an.paired_bootstrap(a, b, strata=list("aabbaabb"), n_boot=500)
    assert result.diff == pytest.approx(0.5)
    assert result.low <= result.diff <= result.high
    assert result.p_one_sided < 0.05
    same = an.paired_bootstrap(a, a, n_boot=50)
    assert same.diff == 0 and same.p_one_sided == 1.0


def _record(i: int, correct: bool, **kwargs: Any) -> QuestionRecord:
    base: dict[str, Any] = {
        "question_id": f"q{i}",
        "template": "compare_overall" if i % 2 else "datatype_score",
        "answer_type": "category",
        "popularity_tercile": ("low", "mid", "high")[i % 3],
        "condition": "llm_only",
        "model_id": "m",
        "parse_ok": True,
        "parse_mode": "strict",
        "correct": correct,
        "score": float(correct),
        "confidence": 0.8,
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "cost_usd": 0.001,
        "latency_s": float(i + 1),
    }
    base.update(kwargs)
    return QuestionRecord.model_validate(base)


def _write_run(
    root: Path,
    run_id: str,
    records: list[QuestionRecord],
    condition: str = "llm_only",
    model: dict[str, Any] | None = None,
) -> Path:
    run_dir = root / run_id
    run_dir.mkdir(parents=True)
    meta = {
        "run_id": run_id,
        "model": model or {"id": "m", "provider": "openrouter"},
        "condition": condition,
        "split": "dev",
    }
    (run_dir / RUN_NAME).write_text(json.dumps(meta))
    (run_dir / RECORDS_NAME).write_text(
        "".join(r.model_dump_json() + "\n" for r in records)
    )
    return run_dir


def test_summarize(tmp_path: Path) -> None:
    records = [_record(i, i < 6, answer_logprob=-0.1) for i in range(8)]
    records.append(_record(8, False, parse_ok=False, parse_mode=None, confidence=None))
    records.append(_record(9, False, parse_ok=False, error="HTTP 503", confidence=None))
    run = an.load_run(_write_run(tmp_path, "r1", records))
    s = an.summarize(run)
    assert s.overall.n == 10 and s.overall.correct == 6
    assert s.provider == "openrouter" and s.split == "dev"
    assert list(s.by_template) == ["datatype_score", "compare_overall"]
    assert list(s.by_tercile) == ["low", "mid", "high"]
    assert s.confidence_missing == 2 and s.parse_failures == 1 and s.errors == 1
    assert s.confidence_missing_parsed == 0
    assert s.strict_json == 9
    conf = [0.8] * 8 + [0.5, 0.5]
    correct = [i < 6 for i in range(10)]
    assert s.brier == pytest.approx(an.brier(conf, correct))
    assert s.logprob_n == 8
    assert s.cost_usd == pytest.approx(0.01)
    assert s.cost_per_correct == pytest.approx(0.01 / 6)
    assert s.tokens_per_correct == pytest.approx(1100 / 6)
    assert s.seconds_per_correct == pytest.approx(55 / 6)
    assert s.latency_median == pytest.approx(5.5)
    assert s.nominal_label == "" and s.nominal_cost_usd is None
    assert "Nominal cost" not in an.format_report([run])


def test_nominal_cost(tmp_path: Path) -> None:
    price = {
        "input_usd_per_mtok": 0.024,
        "output_usd_per_mtok": 0.144,
        "label": "nominal (OpenRouter list price, run locally)",
    }
    model = {"id": "q", "provider": "llama_server", "nominal_price": price}
    records = [_record(i, i < 2, cost_usd=0.0) for i in range(4)]
    run = an.load_run(_write_run(tmp_path, "local", records, model=model))
    s = an.summarize(run)
    per_question = (100 * 0.024 + 10 * 0.144) / 1e6
    assert s.cost_usd == 0.0
    assert s.nominal_cost_usd == pytest.approx(4 * per_question)
    assert s.nominal_cost_per_correct == pytest.approx(2 * per_question)
    text = an.format_report([run])
    assert "## Nominal cost (H4)" in text
    assert "nominal (OpenRouter list price, run locally)" in text
    assert f"{4 * per_question:.4f}" in text and f"{2 * per_question:.6f}" in text
    none_right = [_record(0, False, cost_usd=0.0)]
    s0 = an.summarize(
        an.load_run(_write_run(tmp_path, "zero", none_right, model=model))
    )
    assert math.isinf(s0.nominal_cost_per_correct or 0.0)


def test_summary_edge_cases(tmp_path: Path) -> None:
    records = [
        _record(0, False, cost_usd=None, popularity_tercile=None, template="custom")
    ]
    s = an.summarize(an.load_run(_write_run(tmp_path, "r", records)))
    assert s.cost_usd is None and s.cost_per_correct is None
    assert math.isinf(s.tokens_per_correct)
    assert list(s.by_tercile) == ["none"] and list(s.by_template) == ["custom"]
    assert s.logprob_n == 0 and math.isnan(s.logprob_ece)
    text = an.format_report([an.load_run(tmp_path / "r")])
    assert "inf" in text and "answer-token" not in text


def test_compare_and_report(tmp_path: Path) -> None:
    a = [_record(i, i < 3) for i in range(10)]
    b = [_record(i, i < 8, answer_logprob=-0.2) for i in range(10)]
    run_a = an.load_run(_write_run(tmp_path, "a", a))
    run_b = an.load_run(_write_run(tmp_path, "b", b))
    pair = an.compare_runs(run_a, run_b)
    assert (pair.pairs, pair.only_a, pair.only_b) == (10, 0, 5)
    assert pair.method == "exact" and pair.p_value == pytest.approx(2 / 32)
    assert pair.accuracy_b == 0.8
    text = an.format_report([run_a, run_b])
    assert "## Paired comparisons (McNemar)" in text
    assert "answer-token probability" in text
    assert "3/10 30%" in text and "8/10 80%" in text
    assert an.report_name([run_a, run_b]) == "a+b"
    empty = an.load_run(_write_run(tmp_path, "c", [_record(99, True)]))
    with pytest.raises(ValueError, match="share no question"):
        an.compare_runs(run_a, empty)


def _step(
    status: str,
    counted: bool = True,
    truncated: bool = False,
    tool: str = "association_score",
    arguments: dict[str, Any] | None = None,
) -> ToolStep:
    return ToolStep.model_validate(
        {
            "turn": 0,
            "call_id": "c",
            "tool": tool,
            "arguments": arguments or {},
            "status": status,
            "counted": counted,
            "truncated": truncated,
        }
    )


def test_duplicate_calls() -> None:
    a = {"target": "BRCA1", "k": 10}
    steps = [
        _step("ok", arguments=a),
        _step("ok", arguments={"k": 10, "target": "BRCA1"}),  # same, key order
        _step("ok", arguments={"target": "BRCA1", "k": 20}),
        _step("ok", tool="known_drugs", arguments=a),
        _step("tool_error", arguments=a),  # failed but counted: a repeat
        _step("over_budget", counted=False, arguments=a),  # not counted
    ]
    assert duplicate_calls(steps) == 2
    assert duplicate_calls([]) == 0


def test_agent_stats_and_condition_table(tmp_path: Path) -> None:
    turns = [AgentTurn(turn=0, with_tools=True), AgentTurn(turn=1, with_tools=True)]
    agent = [
        _record(
            i,
            i < 7,
            condition="agent",
            tool_calls=calls,
            tool_errors=errors,
            budget_exhausted=calls == 12,
            tool_path_covered=covered,
            trace=[_step("ok", truncated=i == 0)]
            + [_step("tool_error")] * errors
            + ([_step("over_budget", counted=False)] if calls == 12 else []),
            turns=turns,
        )
        for i, (calls, errors, covered) in enumerate(
            [(1, 0, True)] * 6
            + [(12, 2, True), (0, 0, False), (3, 1, False)] * 1
            + [(2, 0, True)]
        )
    ]
    stats = an.AgentStats.of(agent)
    assert stats is not None and stats.n == 10
    assert stats.tool_calls == 6 + 12 + 0 + 3 + 2 and stats.max_calls == 12
    assert stats.mean_calls == pytest.approx(2.3) and stats.median_calls == 1
    assert stats.no_calls == 1 and stats.budget_exhausted == 1
    assert stats.tool_errors == 3 and stats.error_rate == pytest.approx(3 / 23)
    assert stats.error_kinds == {"over_budget": 1, "tool_error": 3}
    assert stats.truncated == 1 and stats.mean_turns == 2
    # Every step has the same tool and arguments: the error steps repeat the
    # ok one (2 in the (12, 2) question, 1 in the (3, 1) question).
    assert stats.duplicate_calls == 3 and stats.with_duplicates == 2
    assert stats.path_covered == 8 and stats.accuracy_covered.correct == 7
    assert stats.accuracy_not_covered.n == 2
    assert an.AgentStats.of([_record(0, True)]) is None
    none = an.AgentStats.of([_record(0, True, trace=[], tool_calls=0)])
    assert none is not None and math.isnan(none.error_rate)

    runs = [
        an.load_run(
            _write_run(tmp_path, "llm", [_record(i, i < 2) for i in range(10)])
        ),
        an.load_run(
            _write_run(
                tmp_path,
                "rag",
                [_record(i, i < 5, condition="rag") for i in range(10)],
                "rag",
            )
        ),
        an.load_run(_write_run(tmp_path, "agent", agent, "agent")),
    ]
    summary = an.summarize(runs[2])
    assert set(summary.agent) == {"datatype_score", "compare_overall", "all"}
    text = an.format_report(runs)
    assert "## Agent diagnostics" in text and "### agent" in text
    assert "3/23 (13%)" in text and "over_budget 1, tool_error 3" in text
    assert "| 3 in 2 q. |" in text
    table = text.split("## Conditions compared: m on dev")[1]
    assert "| template | llm_only | rag | agent |" in table
    assert "| **overall** | 2/10 20%" in table
    assert "McNemar agent vs rag: 10 pairs, only agent correct 2" in table
    assert "McNemar rag vs llm_only" in table and "descriptive" in table
    single = an.format_report(runs[:1])
    assert "Conditions compared" not in single and "Agent diagnostics" not in single
