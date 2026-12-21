"""Tests for the error analysis (``tbench errors``)."""

import csv
import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from targetbench import analysis as an
from targetbench import cli
from targetbench import errors as er
from targetbench.benchmark import MANIFEST_NAME, sha256_file, write_benchmark
from targetbench.eval import RECORDS_NAME, RUN_NAME, QuestionRecord
from targetbench.questions import Question
from targetbench.rag.cards import CARDS_NAME, write_cards
from targetbench.rag.index import RetrievedCard
from targetbench.trace import AgentTurn, ToolStep

runner = CliRunner()


def _record(condition: str, qid: str = "q", **kwargs: Any) -> QuestionRecord:
    base: dict[str, Any] = {
        "question_id": qid,
        "template": "depmap_top_tissue",
        "answer_type": "category",
        "condition": condition,
        "model_id": "m",
        "parse_ok": True,
        "answer": "liver",
        "confidence": 0.95,
        "reference": "testis",
        "popularity_tercile": "low",
    }
    return QuestionRecord(**(base | kwargs))


def _step(tool: str, **kwargs: Any) -> ToolStep:
    return ToolStep(turn=0, call_id="c", tool=tool, status="ok", **kwargs)


def _card(card_id: str) -> RetrievedCard:
    return RetrievedCard(card_id=card_id, kind=card_id.split(":")[0], rank=1, score=0.1)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"parse_ok": False}, "format_unparsed"),
        ({"error": "timeout"}, "format_unparsed"),
        ({"confidence": None}, "abstain_low_confidence"),
        ({"answer": None}, "abstain_low_confidence"),
        ({"confidence": 0.5}, "abstain_low_confidence"),
        ({"confidence": 0.8}, "confident_wrong"),
    ],
)
def test_classify_llm_only(kwargs: dict[str, Any], expected: str) -> None:
    assert er.classify(_record("llm_only", **kwargs)) == expected


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"parse_ok": False, "retrieved": [_card("a:1")]}, "format_unparsed"),
        ({"retrieved": None}, "evidence_missing"),
        ({"retrieved": [_card("a:1")], "evidence_hit": False}, "evidence_missing"),
        ({"retrieved": [_card("a:1")], "evidence_hit": True}, "evidence_present_wrong"),
        ({"retrieved": [_card("a:1")]}, "evidence_unknown"),
    ],
)
def test_classify_rag(kwargs: dict[str, Any], expected: str) -> None:
    assert er.classify(_record("rag", **kwargs)) == expected


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"budget_exhausted": True, "parse_ok": False}, "budget_exhausted"),
        ({"parse_ok": False, "tool_path_covered": True}, "format_unparsed"),
        ({"tool_path_covered": False}, "wrong_tool_path"),
        ({"tool_path_covered": True}, "misread_tool_output"),
        ({}, "other"),
    ],
)
def test_classify_agent(kwargs: dict[str, Any], expected: str) -> None:
    assert er.classify(_record("agent", **kwargs)) == expected


def test_classify_unknown_condition() -> None:
    with pytest.raises(ValueError, match="unknown condition"):
        er.classify(_record("oracle"))


def _agent_record(qid: str, **kwargs: Any) -> QuestionRecord:
    trace = [
        _step("gwas_loci_for_disease", arguments={"disease": "EFO_1"}, truncated=True),
        _step("gwas_loci_for_disease", arguments={"disease": "EFO_1"}),
        ToolStep(turn=1, call_id="d", tool="nope", status="unknown_tool"),
    ]
    turns = [
        AgentTurn(turn=0, with_tools=True, n_tool_calls=3),
        AgentTurn(turn=1, with_tools=False),
    ]
    base: dict[str, Any] = {
        "template": "gwas_lead_l2g_gene",
        "answer": "GENE1",
        "reference": "GENE2",
        "tool_calls": 3,
        "trace": trace,
        "turns": turns,
        "budget_exhausted": True,
        "tool_path_covered": True,
    }
    return _record("agent", qid, **(base | kwargs))


def test_error_row_agent_diagnostics() -> None:
    run = an.Run(run_id="r", meta={}, records=[_agent_record("a1")])
    row = er.error_row(run, run.records[0])
    assert row.error_class == "budget_exhausted"
    assert row.overconfident
    assert (row.duplicate_calls, row.truncated_results) == (1, 1)
    assert row.final_turn_forced and row.tool_calls == 3
    assert row.tools.startswith("gwas_loci_for_disease(disease=EFO_1) > ")
    assert row.tools.endswith("nope()[unknown_tool]")
    assert row.gold == "GENE2" and row.predicted == "GENE1"
    unparsed = _record("rag", parse_ok=False, reply="not json " * 40, answer=None)
    row = er.error_row(run, unparsed)
    assert row.predicted.startswith("not json") and row.predicted.endswith("...")
    assert row.tool_calls is None and row.evidence_hit is None
    assert not er.error_row(run, _record("llm_only", confidence=None)).overconfident


def _run_dir(root: Path, name: str, records: list[QuestionRecord], **meta: Any) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True)
    condition = records[0].condition
    info = {
        "run_id": name,
        "model": {"id": "m"},
        "condition": condition,
        "split": "dev",
    } | meta
    (run_dir / RUN_NAME).write_text(json.dumps(info))
    (run_dir / RECORDS_NAME).write_text(
        "".join(r.model_dump_json() + "\n" for r in records)
    )
    return run_dir


def _question(qid: str, template: str, answer: str, **params: Any) -> Question:
    return Question(
        id=qid,
        template=template,
        params=params,
        prompt=f"Which answer for {qid}?",
        answer=answer,
        answer_type="category",
        release="26.12",
    )


QUESTIONS = [
    _question("depmap_top_tissue-1", "depmap_top_tissue", "testis", target_id="T1"),
    _question("depmap_top_tissue-2", "depmap_top_tissue", "testis", target_id="T2"),
    _question("gwas_lead_l2g_gene-1", "gwas_lead_l2g_gene", "GENE2"),
    _question("multihop_gwas_essential-1", "multihop_gwas_essential", "G1"),
]
CARDS = [
    {
        "card_id": "target:T1",
        "kind": "target",
        "entity_ids": ["T1"],
        "text": "testis",
        "release": "26.12",
    },
    {
        "card_id": "disease:D",
        "kind": "disease",
        "entity_ids": ["D"],
        "text": "x",
        "release": "26.12",
    },
]


def _complete(records: list[QuestionRecord]) -> list[QuestionRecord]:
    """Test-split fixture: every question once, with its own template.

    ``tbench errors`` checks test runs for completeness; the added answers are
    correct, so the error counts do not change.
    """
    by_id = {q.id: q for q in QUESTIONS}
    fixed = [
        r.model_copy(update={"template": by_id[r.question_id].template})
        for r in records
    ]
    done = {r.question_id for r in records}
    condition = records[0].condition
    extra = [
        _record(condition, q.id, template=q.template, correct=True)
        for q in QUESTIONS
        if q.id not in done
    ]
    return fixed + extra


def _runs(
    root: Path, split: str, sha: str | None = None, bench: Path | None = None
) -> list[Path]:
    llm = [
        _record("llm_only", "depmap_top_tissue-1"),
        _record("llm_only", "depmap_top_tissue-2", confidence=0.3),
        _record("llm_only", "gwas_lead_l2g_gene-1", correct=True),
    ]
    rag = [
        _record("rag", "depmap_top_tissue-1", retrieved=[_card("target:T1")]),
        _record("rag", "depmap_top_tissue-2", retrieved=[_card("disease:D")]),
        _record(
            "rag",
            "multihop_gwas_essential-1",
            template="multihop_gwas_essential",
            retrieved=None,
            confidence=0.7,
        ),
    ]
    if split == "dev":
        rag[0] = rag[0].model_copy(update={"evidence_hit": True, "evidence_recall": 1})
        rag[1] = rag[1].model_copy(update={"evidence_hit": False, "evidence_recall": 0})
    agent = [
        _agent_record("gwas_lead_l2g_gene-1", budget_exhausted=False),
        _record("agent", "depmap_top_tissue-1", correct=True),
    ]
    settings: dict[str, Any] = {
        "condition_settings": {"retrieval": {"cards_sha256": sha}}
    }
    hashes: dict[str, Any] = {}
    if split == "test":
        llm, rag, agent = _complete(llm), _complete(rag), _complete(agent)
    if bench is not None:
        hashes["benchmark"] = {
            "version": "v1",
            f"{split}.jsonl": sha256_file(bench / f"{split}.jsonl"),
            MANIFEST_NAME: sha256_file(bench / MANIFEST_NAME),
        }
        settings |= hashes
    return [
        _run_dir(root, f"{split}__agent__m", agent, split=split, **hashes),
        _run_dir(root, f"{split}__llm_only__m", llm, split=split, **hashes),
        _run_dir(root, f"{split}__rag__m", rag, split=split, **settings),
    ]


def test_format_errors_dev(tmp_path: Path) -> None:
    runs = [an.load_run(p) for p in _runs(tmp_path, "dev")]
    rows = er.error_rows(runs)
    assert len(rows) == 6
    text = er.format_errors(runs, rows, {q.id: q.prompt for q in QUESTIONS})
    assert text.startswith("# Error analysis (dev)")
    assert (
        "| dev__llm_only__m | 2/3 | 1 | abstain_low_confidence 1, confident_wrong 1 |"
        in text
    )
    assert "evidence_missing 2, evidence_present_wrong 1" in text
    assert "| dev__agent__m | 1/2 | 1 | misread_tool_output 1 |" in text
    # Model then condition order: llm_only, rag, agent.
    assert text.index("| dev__llm_only__m |") < text.index("| dev__agent__m |")
    assert "## Agent errors" in text and "## Case studies" in text
    assert "- Question: Which answer for gwas_lead_l2g_gene-1?" in text
    cases = er.select_cases(rows)
    assert [(c.condition, c.question_id) for c in cases] == [
        ("agent", "gwas_lead_l2g_gene-1"),
        ("rag", "depmap_top_tissue-1"),
        ("rag", "multihop_gwas_essential-1"),
        ("llm_only", "depmap_top_tissue-1"),
    ]
    path = er.write_csv(rows, tmp_path / "out" / "e.csv")
    with path.open() as handle:
        table = list(csv.DictReader(handle))
    assert len(table) == 6 and tuple(table[0]) == er.CSV_FIELDS
    empty = er.format_errors(runs[1:2], [])
    assert "## Case studies" not in empty and "## Agent errors" not in empty


def test_cli_errors(tmp_path: Path) -> None:
    bench = tmp_path / "bench"
    bench.mkdir()
    write_benchmark({"dev": QUESTIONS, "test": QUESTIONS}, bench, {"seed": 0})
    rag = tmp_path / "rag"
    sha = write_cards(CARDS, rag / CARDS_NAME)["cards_sha256"]
    out = tmp_path / "results"
    dev = _runs(tmp_path / "runs", "dev")
    args = ["errors", *map(str, dev), "--out-dir", str(out)]
    result = runner.invoke(cli.app, [*args, "--benchmark-dir", str(bench)])
    assert result.exit_code == 0, result.output
    assert (out / "errors__dev.md").exists() and (out / "errors__dev.csv").exists()

    test = _runs(tmp_path / "runs", "test", sha, bench)
    args = ["errors", *map(str, test), "--out-dir", str(out)]
    args += ["--benchmark-dir", str(bench), "--rag-dir", str(rag)]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 2 and "frozen" in result.output
    assert not (out / "errors__test.md").exists()
    result = runner.invoke(cli.app, [*args, "--confirm-frozen"])
    assert result.exit_code == 0, result.output
    text = (out / "errors__test.md").read_text()
    # Evidence recall filled from the recorded card ids.
    assert (
        # 3 wrong of 4: the test fixture answers the whole split (validation).
        "| test__rag__m | 3/4 | 2 | evidence_missing 2, evidence_present_wrong 1 |"
        in (text)
    )

    mixed = ["errors", str(dev[0]), str(test[0]), "--benchmark-dir", str(bench)]
    result = runner.invoke(cli.app, mixed)
    assert result.exit_code == 2 and "several splits" in result.output
    bad = ["errors", str(test[2]), "--benchmark-dir", str(bench), "--confirm-frozen"]
    result = runner.invoke(cli.app, [*bad, "--rag-dir", str(tmp_path / "none")])
    assert result.exit_code == 2 and "not found" in result.output.lower()
