"""Tests for the evaluation harness (fake client, no network)."""

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from targetbench import cli
from targetbench import eval as ev
from targetbench.benchmark import BENCHMARK_DIR, FrozenSplitError, load_split
from targetbench.llm import (
    ChatResult,
    LLMError,
    Message,
    ModelConfig,
    TokenLogprob,
    ToolCall,
    ToolSchema,
    Usage,
)
from targetbench.questions import TEMPLATES, Question

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / BENCHMARK_DIR
CONFIG = ModelConfig(
    id="fake",
    provider="llama_server",
    model="fake:1b",
    base_url="http://127.0.0.1:1",
    logprobs=True,
)


def _tokens(text: str) -> list[TokenLogprob]:
    return [TokenLogprob(token=ch, logprob=-0.01) for ch in text]


class FakeClient:
    """Answers correctly from a reference table, with scripted exceptions."""

    provider = "llama_server"
    model = "fake:1b"

    def __init__(self, reply: Callable[[Question], str]) -> None:
        self.reply = reply
        self.questions = {q.prompt: q for q in load_split("dev", directory=BENCH)}
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSchema] | None = None,
        *,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        seed: int | None = 0,
        logprobs: bool = False,
    ) -> ChatResult:
        self.calls.append(
            {"messages": list(messages), "max_tokens": max_tokens, "seed": seed}
        )
        # RAG puts the retrieved context before the question.
        prompt = messages[-1]["content"].rsplit("\n\nQuestion: ", 1)[-1]
        text = self.reply(self.questions[prompt])
        if text == "RAISE":
            raise LLMError("HTTP 503 forever", retries=5)
        return ChatResult(
            text=text,
            usage=Usage(prompt_tokens=100, completion_tokens=10),
            cost_usd=0.0,
            latency_s=0.5,
            model="fake:1b",
            provider="llama_server",
            logprobs=_tokens(text) if logprobs else None,
            finish_reason="stop",
        )

    def assistant_message(self, result: ChatResult) -> Message:
        return {"role": "assistant", "content": result.text}

    def tool_message(self, call: ToolCall, content: str) -> Message:
        return {"role": "tool", "content": content}

    def model_info(self) -> dict[str, Any]:
        return {"digest": "d1"}

    def close(self) -> None:
        self.closed = True


def _correct(question: Question) -> str:
    return json.dumps({"answer": question.answer, "confidence": 0.9})


def test_system_prompt_matches_protocol() -> None:
    protocol = (ROOT / "PROTOCOL.md").read_text()
    section = protocol.split("## 3. Conditions")[1].split("## 4.")[0]
    block = re.search(r"```text\n(.*?)\n```", section, re.S)
    assert block is not None
    assert block.group(1) == ev.SYSTEM_PROMPT_SKELETON
    for paragraph in ev.CONDITION_PARAGRAPHS.values():
        assert f'"{paragraph}"' in section
    prompt = ev.system_prompt("llm_only")
    assert ev.CONDITION_PLACEHOLDER not in prompt
    assert "it integrates). Answer from your own knowledge.\nReply" in prompt


@pytest.mark.parametrize(
    ("text", "ok", "mode", "answer", "confidence"),
    [
        ('{"answer": "TP53", "confidence": 0.7}', True, "strict", "TP53", 0.7),
        (
            '<think>maybe {"answer": "X"}</think>\n{"answer": 0.3, "confidence": "8%"}',
            True,
            "strict",
            0.3,
            0.08,
        ),
        ('reasoning...</think>{"answer": [1, 2]}', True, "strict", [1, 2], None),
        (
            'Here:\n```json\n{"answer": "up", "confidence": 1.4}\n```',
            True,
            "fenced",
            "up",
            1.0,
        ),
        (
            'I think {"a": 1} then {"answer": "B", "confidence": -2} done',
            True,
            "embedded",
            "B",
            0.0,
        ),
        ('{"answer": null, "confidence": "high"}', True, "strict", None, None),
        ('{"answer": "A", "confidence": true}', True, "strict", "A", None),
        ('{"answer": "A", "confidence": "nan"}', True, "strict", "A", None),
        ('```\n{"x": 1}\n``` {"broken": ', False, None, None, None),
        ("", False, None, None, None),
        ('"just a string"', False, None, None, None),
    ],
)
def test_parse_reply(
    text: str, ok: bool, mode: str | None, answer: Any, confidence: float | None
) -> None:
    parsed = ev.parse_reply(text)
    assert parsed.ok is ok
    assert parsed.mode == mode
    assert parsed.answer == answer
    assert parsed.confidence == confidence
    if not ok:
        assert parsed.error


def test_answer_logprob() -> None:
    tokens = [
        TokenLogprob(token='{"answer', logprob=-0.5),
        TokenLogprob(token='": "', logprob=-0.25),
        TokenLogprob(token='TP53"', logprob=-1.0),
        TokenLogprob(token=', "confidence": 0.9}', logprob=-2.0),
    ]
    # Tokens overlapping the answer value '"TP53"': the 2nd and 3rd.
    assert ev.answer_logprob(tokens) == pytest.approx(-1.25)
    assert ev.answer_logprob(None) is None
    assert ev.answer_logprob(_tokens("no json")) is None
    assert ev.answer_logprob(_tokens('{"answer" 1}')) is None
    assert ev.answer_logprob(_tokens('{"answer": ]')) is None


def test_select_questions_round_robin() -> None:
    questions = load_split("dev", directory=BENCH)
    chosen = ev.select_questions(questions, 24)
    assert len(chosen) == 24
    assert {q.template for q in chosen} == {q.template for q in questions}
    assert all(sum(q.template == t for q in chosen) == 3 for t in TEMPLATES)
    assert ev.select_questions(questions, None) == questions
    assert ev.select_questions(questions, 500) == questions
    assert len(ev.select_questions(questions, 5)) == 5


def test_conditions_registry(tmp_path: Path) -> None:
    assert isinstance(ev.get_condition("llm_only"), ev.LLMOnly)
    assert ev.get_condition("llm_only").settings() == {}
    with pytest.raises(FileNotFoundError, match="build-index"):
        ev.get_condition("rag", index_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="build-store"):
        ev.get_condition("agent", store_path=tmp_path / "none.duckdb")
    with pytest.raises(ValueError, match="Unknown condition"):
        ev.get_condition("oracle")


def _reply_mix(question: Question) -> str:
    if question.template == "datatype_score":
        return "I don't know."
    if question.template == "top5_genetic":
        return "RAISE"
    return _correct(question)


def test_run_eval_writes_records_and_resumes(tmp_path: Path) -> None:
    client = FakeClient(_reply_mix)
    run_dir = ev.run_eval(
        CONFIG, "llm_only", "dev", limit=16, runs_dir=tmp_path, client=client
    )
    assert run_dir == tmp_path / "dev__llm_only__fake"
    records = ev.read_records(run_dir / ev.RECORDS_NAME)
    assert len(records) == 16 and len(client.calls) == 16
    assert not client.closed
    assert client.calls[0]["messages"][0]["content"] == ev.system_prompt("llm_only")
    assert client.calls[0]["max_tokens"] == CONFIG.max_tokens
    by_template = {r.template: r for r in records}
    unparsed = by_template["datatype_score"]
    assert not unparsed.parse_ok and not unparsed.correct
    assert unparsed.confidence is None and unparsed.error is None
    failed = by_template["top5_genetic"]
    assert failed.error and failed.retries == 5 and failed.parse_error
    good = by_template["compare_overall"]
    assert good.correct and good.confidence == 0.9 and good.parse_mode == "strict"
    assert good.answer_logprob == pytest.approx(-0.01 * len(json.dumps(good.answer)))
    assert good.served_model == "fake:1b" and good.prompt_tokens == 100
    meta = json.loads((run_dir / ev.RUN_NAME).read_text())
    assert meta["totals"]["done"] == 16
    assert meta["totals"]["errors"] == 2 and meta["totals"]["parse_failures"] == 2
    assert meta["totals"]["correct"] == 12
    assert meta["finished_at"] and meta["backend"] == {"digest": "d1"}
    assert len(meta["benchmark"]["dev.jsonl"]) == 64
    assert meta["git_commit"]

    # Simulate a crash mid-write, then resume on the full split.
    path = run_dir / ev.RECORDS_NAME
    path.write_text(path.read_text() + '{"question_id": "trunc')
    client = FakeClient(_correct)
    ev.run_eval(CONFIG, "llm_only", "dev", runs_dir=tmp_path, client=client)
    records = ev.read_records(path)
    assert len(records) == 80 and len(client.calls) == 64
    assert len({r.question_id for r in records}) == 80
    meta = json.loads((run_dir / ev.RUN_NAME).read_text())
    assert meta["totals"]["done"] == 80 and len(meta["resumed_at"]) == 1

    # Nothing left: no request.
    client = FakeClient(_correct)
    ev.run_eval(CONFIG, "llm_only", "dev", runs_dir=tmp_path, client=client)
    assert client.calls == []

    other = CONFIG.model_copy(update={"max_tokens": 10})
    with pytest.raises(ValueError, match="different model"):
        ev.run_eval(other, "llm_only", "dev", runs_dir=tmp_path, client=client)


def test_run_eval_guards(tmp_path: Path) -> None:
    client = FakeClient(_correct)
    with pytest.raises(FrozenSplitError):
        ev.run_eval(CONFIG, "llm_only", "test", runs_dir=tmp_path, client=client)
    with pytest.raises(ValueError, match="--limit"):
        ev.run_eval(
            CONFIG,
            "llm_only",
            "test",
            confirm_frozen=True,
            limit=3,
            runs_dir=tmp_path,
            client=client,
        )
    with pytest.raises(FileNotFoundError):
        ev.run_eval(
            CONFIG,
            "agent",
            "dev",
            runs_dir=tmp_path,
            client=client,
            condition_options={"store_path": tmp_path / "none.duckdb"},
        )
    assert not list(tmp_path.iterdir())


def test_run_eval_closes_own_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeClient(_correct)
    monkeypatch.setattr(ev, "make_client", lambda config: client)
    ev.run_eval(CONFIG, "llm_only", "dev", limit=2, runs_dir=tmp_path)
    assert client.closed


runner = CliRunner()


def test_cli_run_and_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    client = FakeClient(_correct)
    monkeypatch.setattr(ev, "make_client", lambda config: client)
    runs = tmp_path / "runs"
    args = ["run", "--model", "qwen3.5-9b", "--limit", "8", "--runs-dir", str(runs)]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    run_dir = runs / "dev__llm_only__qwen3.5-9b"
    assert run_dir.is_dir() and client.closed
    out = tmp_path / "results"
    result = runner.invoke(cli.app, ["report", str(run_dir), "--out-dir", str(out)])
    assert result.exit_code == 0, result.output
    assert "8/8 100%" in result.output
    assert (out / "dev__llm_only__qwen3.5-9b.md").exists()

    result = runner.invoke(cli.app, ["run", "--model", "nope"])
    assert result.exit_code == 2 and "Unknown model" in result.output
    result = runner.invoke(cli.app, ["run", "--model", "qwen3.5-9b", "--split", "test"])
    assert result.exit_code == 2 and "--confirm-frozen" in result.output
