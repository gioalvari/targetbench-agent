"""Error analysis of finished runs (``tbench errors``).

Reads only the run records (no model, no retrieval, no tool call) and lists
every wrong answer with the diagnostics of its condition, then assigns it
one error class with the deterministic rules below (first match wins).

All conditions
    ``overconfident`` is a flag, not a class: confidence >= 0.9.

llm_only
    1. ``format_unparsed``: the reply did not parse (or a transport error).
    2. ``abstain_low_confidence``: no answer, or confidence < 0.8 (a missing
       confidence counts as 0.5, as in the analysis).
    3. ``confident_wrong``: confidence >= 0.8.

rag
    1. ``format_unparsed``: as above.
    2. ``evidence_missing``: the retrieved cards miss part of the question's
       gold evidence (``evidence_hit`` false), or nothing was retrieved.
    3. ``evidence_present_wrong``: all the gold evidence was retrieved.
    4. ``evidence_unknown``: no evidence requirement for the template.

agent
    1. ``budget_exhausted``: the tool budget was spent and the final no-tools
       turn was forced.
    2. ``format_unparsed``: as above.
    3. ``wrong_tool_path``: the successful calls do not cover the template's
       declared tool path (``tool_path_covered`` false).
    4. ``misread_tool_output``: the tool path was covered, so the tools that
       return the gold answer were called successfully, yet the answer
       differs. Tool results are not stored in the records (only their size),
       so this is a proxy: the call arguments may still name another entity.
    5. ``other``: anything else (e.g. no coverage diagnostic).

Test evidence recall is filled from the recorded card ids
(:func:`targetbench.hypotheses.fill_evidence`) when questions and cards are
given.
"""

import csv
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from targetbench.analysis import CONDITION_ORDER, MISSING_CONFIDENCE, Run
from targetbench.eval import QuestionRecord
from targetbench.hypotheses import fill_evidence
from targetbench.questions import Question
from targetbench.rag.diagnostics import CardInfo
from targetbench.trace import duplicate_calls

CONFIDENT = 0.8
OVERCONFIDENT = 0.9
MAX_CASES = 5
MAX_TEXT = 160
CLASSES: dict[str, tuple[str, ...]] = {
    "llm_only": ("format_unparsed", "abstain_low_confidence", "confident_wrong"),
    "rag": (
        "format_unparsed",
        "evidence_missing",
        "evidence_present_wrong",
        "evidence_unknown",
    ),
    "agent": (
        "budget_exhausted",
        "format_unparsed",
        "wrong_tool_path",
        "misread_tool_output",
        "other",
    ),
}
CSV_FIELDS = (
    "run",
    "model",
    "condition",
    "template",
    "question_id",
    "gold",
    "predicted",
    "confidence",
    "popularity_tercile",
    "error_class",
    "overconfident",
    "evidence_recall",
    "evidence_hit",
    "tool_calls",
    "budget_exhausted",
    "duplicate_calls",
    "truncated_results",
    "final_turn_forced",
    "tool_path_covered",
    "tools",
)


class ErrorRow(BaseModel):
    """One wrong answer with its diagnostics.

    Attributes
    ----------
    run, model, condition, template, question_id : str
        Identity.
    gold, predicted : str
        Reference and parsed answer as compact JSON (``predicted`` is the raw
        reply, trimmed, when it did not parse).
    confidence : float or None
        Verbalised confidence.
    popularity_tercile : str or None
        Popularity stratum.
    error_class : str
        Class assigned by the rules of this module.
    overconfident : bool
        Confidence >= 0.9.
    evidence_recall, evidence_hit
        RAG retrieval diagnostics (``None`` elsewhere).
    tool_calls, budget_exhausted, duplicate_calls, truncated_results,
    final_turn_forced, tool_path_covered
        Agent loop diagnostics (``None`` elsewhere).
    tools : str
        Agent tool sequence, ``tool(args)`` joined by `` > `` (trimmed).
    """

    run: str
    model: str
    condition: str
    template: str
    question_id: str
    gold: str
    predicted: str
    confidence: float | None
    popularity_tercile: str | None
    error_class: str
    overconfident: bool
    evidence_recall: float | None = None
    evidence_hit: bool | None = None
    tool_calls: int | None = None
    budget_exhausted: bool | None = None
    duplicate_calls: int | None = None
    truncated_results: int | None = None
    final_turn_forced: bool | None = None
    tool_path_covered: bool | None = None
    tools: str = ""


def _short(value: Any, limit: int = MAX_TEXT) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _unparsed(record: QuestionRecord) -> bool:
    return not record.parse_ok or record.error is not None


def _final_forced(record: QuestionRecord) -> bool:
    turns = record.turns or []
    return bool(turns) and not turns[-1].with_tools


def classify(record: QuestionRecord) -> str:
    """Error class of a wrong answer (rules in the module docstring).

    Parameters
    ----------
    record : QuestionRecord
        A wrong answer.

    Returns
    -------
    str
        One of :data:`CLASSES` for the record's condition.

    Raises
    ------
    ValueError
        Unknown condition.
    """
    if record.condition == "llm_only":
        if _unparsed(record):
            return "format_unparsed"
        confidence = (
            MISSING_CONFIDENCE if record.confidence is None else record.confidence
        )
        if record.answer is None or confidence < CONFIDENT:
            return "abstain_low_confidence"
        return "confident_wrong"
    if record.condition == "rag":
        if _unparsed(record):
            return "format_unparsed"
        if record.evidence_hit is False or not record.retrieved:
            return "evidence_missing"
        if record.evidence_hit:
            return "evidence_present_wrong"
        return "evidence_unknown"
    if record.condition == "agent":
        if record.budget_exhausted:
            return "budget_exhausted"
        if _unparsed(record):
            return "format_unparsed"
        if record.tool_path_covered is False:
            return "wrong_tool_path"
        if record.tool_path_covered:
            return "misread_tool_output"
        return "other"
    raise ValueError(f"unknown condition {record.condition!r}")


def tool_sequence(record: QuestionRecord, limit: int = 400) -> str:
    """Compact agent trace: ``tool(arg=value, ...)`` per call.

    Parameters
    ----------
    record : QuestionRecord
        Agent record.
    limit : int, default 400
        Characters kept.

    Returns
    -------
    str
        Calls joined by `` > ``; failed calls carry their status.
    """
    parts = []
    for step in record.trace or []:
        args = ",".join(f"{k}={_short(v, 40)}" for k, v in step.arguments.items())
        status = "" if step.ok else f"[{step.status}]"
        parts.append(f"{step.tool}({args}){status}")
    return _short(" > ".join(parts), limit)


def error_row(run: Run, record: QuestionRecord) -> ErrorRow:
    """Diagnostics of one wrong answer.

    Parameters
    ----------
    run : Run
        Run of the record.
    record : QuestionRecord
        A wrong answer.

    Returns
    -------
    ErrorRow
        Row of the error table.
    """
    predicted = _short(record.answer) if record.parse_ok else _short(record.reply or "")
    row: dict[str, Any] = {
        "run": run.run_id,
        "model": record.model_id,
        "condition": record.condition,
        "template": record.template,
        "question_id": record.question_id,
        "gold": _short(record.reference),
        "predicted": predicted,
        "confidence": record.confidence,
        "popularity_tercile": record.popularity_tercile,
        "error_class": classify(record),
        "overconfident": (record.confidence or 0.0) >= OVERCONFIDENT,
    }
    if record.condition == "rag":
        row["evidence_recall"] = record.evidence_recall
        row["evidence_hit"] = record.evidence_hit
    if record.condition == "agent":
        trace = record.trace or []
        row |= {
            "tool_calls": record.tool_calls,
            "budget_exhausted": bool(record.budget_exhausted),
            "duplicate_calls": duplicate_calls(trace),
            "truncated_results": sum(s.truncated for s in trace),
            "final_turn_forced": _final_forced(record),
            "tool_path_covered": record.tool_path_covered,
            "tools": tool_sequence(record),
        }
    return ErrorRow(**row)


def error_rows(
    runs: Sequence[Run],
    questions: Mapping[str, Question] | None = None,
    cards: Mapping[str, CardInfo] | None = None,
) -> list[ErrorRow]:
    """Rows of every wrong answer of the runs.

    Parameters
    ----------
    runs : Sequence[Run]
        Runs to analyse.
    questions : Mapping[str, Question] or None
        Questions by id; with ``cards``, used to fill RAG evidence recall
        missing from the records (test runs).
    cards : Mapping[str, CardInfo] or None
        Card lookup (:func:`targetbench.rag.diagnostics.load_cards`).

    Returns
    -------
    list[ErrorRow]
        Rows in run order, then record order.
    """
    rows = []
    for run in runs:
        if questions is not None and cards:
            run = fill_evidence(run, questions, cards)
        rows += [error_row(run, r) for r in run.records if not r.correct]
    return rows


def write_csv(rows: Sequence[ErrorRow], path: Path) -> Path:
    """Write the error table as CSV.

    Parameters
    ----------
    rows : Sequence[ErrorRow]
        Rows to write.
    path : Path
        Output file (parents created).

    Returns
    -------
    Path
        ``path``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.model_dump())
    return path


# ---------------------------------------------------------------- report


def _table(header: Sequence[str], body: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(r) + " |" for r in body]


def _ordered(runs: Sequence[Run]) -> list[Run]:
    def key(run: Run) -> tuple[str, int]:
        condition = str(run.meta.get("condition", ""))
        rank = CONDITION_ORDER.index(condition) if condition in CONDITION_ORDER else 99
        return str(run.meta.get("model", {}).get("id", "")), rank

    return sorted(runs, key=key)


def select_cases(rows: Sequence[ErrorRow], limit: int = MAX_CASES) -> list[ErrorRow]:
    """Deterministic case studies.

    Picks, in order and without repeats: up to two agent errors (preferring
    ``gwas_lead_l2g_gene``), the most confident RAG error with its evidence
    retrieved, the most confident RAG miss on ``multihop_gwas_essential``, and
    the most confident llm_only error.

    Parameters
    ----------
    rows : Sequence[ErrorRow]
        Error rows.
    limit : int, default 5
        Most cases returned.

    Returns
    -------
    list[ErrorRow]
        Selected rows.
    """

    def by_conf(row: ErrorRow) -> tuple[float, str, str]:
        return (-(row.confidence or 0.0), row.run, row.question_id)

    agent = sorted(
        (r for r in rows if r.condition == "agent"),
        key=lambda r: (r.template != "gwas_lead_l2g_gene", *by_conf(r)),
    )
    picks: list[ErrorRow] = agent[:2]
    for wanted in (
        lambda r: r.condition == "rag" and r.error_class == "evidence_present_wrong",
        lambda r: r.condition == "rag" and r.template == "multihop_gwas_essential",
        lambda r: r.condition == "llm_only",
    ):
        found = sorted((r for r in rows if wanted(r) and r not in picks), key=by_conf)
        picks += found[:1]
    return picks[:limit]


def _case(row: ErrorRow, prompts: Mapping[str, str]) -> list[str]:
    conf = "n/a" if row.confidence is None else f"{row.confidence:.2f}"
    lines = [
        f"### {row.question_id} ({row.run})",
        "",
    ]
    if row.question_id in prompts:
        lines.append(f"- Question: {_short(prompts[row.question_id])}")
    lines += [
        f"- Gold: `{row.gold}`; predicted: `{row.predicted}` (confidence {conf})",
        f"- Class: {row.error_class}",
    ]
    if row.condition == "rag":
        lines.append(f"- Evidence recall: {row.evidence_recall}")
    if row.condition == "agent":
        lines.append(
            f"- Tool calls {row.tool_calls}, budget exhausted "
            f"{row.budget_exhausted}, duplicates {row.duplicate_calls}, "
            f"truncated {row.truncated_results}, path covered "
            f"{row.tool_path_covered}"
        )
        lines.append(f"- Trace: `{row.tools}`")
    return [*lines, ""]


def format_errors(
    runs: Sequence[Run],
    rows: Sequence[ErrorRow],
    prompts: Mapping[str, str] | None = None,
) -> str:
    """Markdown error analysis.

    Parameters
    ----------
    runs : Sequence[Run]
        Runs analysed (one split).
    rows : Sequence[ErrorRow]
        Their error rows (:func:`error_rows`).
    prompts : Mapping[str, str] or None
        Question text by id, quoted (trimmed) in the case studies.

    Returns
    -------
    str
        Report.
    """
    prompts = prompts or {}
    split = ", ".join(sorted({str(r.meta.get("split", "")) for r in runs}))
    lines = [
        f"# Error analysis ({split})",
        "",
        "Wrong answers only, read from the run records (no model re-run). "
        "Classes follow deterministic rules (first match wins); see "
        "`targetbench.errors`. `misread_tool_output` is a proxy: tool results "
        "are not stored, so it means the tool path was covered and the answer "
        f"is still wrong. Overconfident: confidence >= {OVERCONFIDENT}.",
        "",
        "## Errors per class",
        "",
    ]
    by_run: dict[str, list[ErrorRow]] = {}
    for row in rows:
        by_run.setdefault(row.run, []).append(row)
    body = []
    for run in _ordered(runs):
        mine = by_run.get(run.run_id, [])
        condition = str(run.meta.get("condition", ""))
        counts = Counter(r.error_class for r in mine)
        classes = ", ".join(
            f"{c} {counts[c]}" for c in CLASSES.get(condition, ()) if counts[c]
        )
        body.append(
            [
                run.run_id,
                f"{len(mine)}/{len(run.records)}",
                str(sum(r.overconfident for r in mine)),
                classes or "-",
            ]
        )
    lines += _table(["run", "wrong", "overconfident", "classes"], body)
    lines += ["", "## Errors per template", ""]
    templates = sorted({r.template for r in rows})
    run_ids = [r.run_id for r in _ordered(runs)]
    per_template: Counter[tuple[str, str]] = Counter((r.run, r.template) for r in rows)
    lines += _table(
        ["template", *run_ids],
        [[t, *(str(per_template[(run, t)]) for run in run_ids)] for t in templates],
    )
    agent = [r for r in rows if r.condition == "agent"]
    if agent:
        lines += ["", "## Agent errors", ""]
        lines += _table(
            ["run", "question", "class", "gold", "predicted", "calls", "forced"],
            [
                [
                    r.run,
                    r.question_id,
                    r.error_class,
                    f"`{_short(r.gold, 60)}`",
                    f"`{_short(r.predicted, 60)}`",
                    str(r.tool_calls),
                    str(r.final_turn_forced),
                ]
                for r in agent
            ],
        )
    cases = select_cases(rows)
    if cases:
        lines += ["", "## Case studies", ""]
        for row in cases:
            lines += _case(row, prompts)
    return "\n".join(lines).rstrip() + "\n"
