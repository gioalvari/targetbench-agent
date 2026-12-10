"""Tests for the OpenRouter and Ollama chat clients (mocked HTTP, no network)."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from targetbench.llm import (
    OPENROUTER_KEY_ENV,
    ChatResult,
    LLMError,
    ModelConfig,
    OllamaClient,
    OpenRouterClient,
    ToolCall,
    Usage,
    load_models,
    make_client,
    parse_tool_call,
)

ROOT = Path(__file__).resolve().parents[1]
KEY = "sk-or-test-secret"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_target",
            "description": "Find a target.",
            "parameters": {"type": "object", "properties": {"query": {}}},
        },
    }
]


class Recorder:
    """httpx handler replaying scripted responses and recording requests."""

    def __init__(self, *responses: httpx.Response | Exception) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def body(self, i: int = -1) -> dict[str, Any]:
        payload: dict[str, Any] = json.loads(self.requests[i].content)
        return payload


def _openrouter(recorder: Recorder, **kwargs: Any) -> OpenRouterClient:
    sleeps: list[float] = []
    client = OpenRouterClient(
        "qwen/qwen4-35b-a3b",
        api_key=KEY,
        transport=httpx.MockTransport(recorder),
        sleep=sleeps.append,
        **kwargs,
    )
    client.sleeps = sleeps  # type: ignore[attr-defined]
    return client


def _or_body(**message: Any) -> dict[str, Any]:
    return {
        "id": "gen-1",
        "model": "qwen/qwen4-35b-a3b-20261201",
        "provider": "Alibaba",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "", **message},
                "logprobs": {
                    "content": [
                        {"token": '{"answer"', "logprob": -0.1},
                        {"token": ": 1}", "logprob": -0.2},
                    ]
                },
            }
        ],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 30,
            "completion_tokens_details": {"reasoning_tokens": 5},
            "cost": 0.0000072,
        },
    }


def test_openrouter_chat_parses_reply_usage_cost_and_logprobs() -> None:
    recorder = Recorder(httpx.Response(200, json=_or_body(content='{"answer": 1}')))
    client = _openrouter(
        recorder,
        provider_routing={"require_parameters": True},
        reasoning={"enabled": False},
    )
    result = client.chat(
        [{"role": "user", "content": "hi"}],
        max_tokens=64,
        temperature=0.0,
        seed=7,
        logprobs=True,
    )
    assert result.text == '{"answer": 1}'
    assert result.usage == Usage(
        prompt_tokens=120, completion_tokens=30, reasoning_tokens=5
    )
    assert result.cost_usd == pytest.approx(7.2e-6)
    assert result.provider == "Alibaba"
    assert result.model == "qwen/qwen4-35b-a3b-20261201"
    assert result.finish_reason == "stop"
    assert result.logprobs is not None and len(result.logprobs) == 2
    assert result.retries == 0 and result.latency_s >= 0
    request = recorder.requests[0]
    assert request.url.path == "/api/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    body = recorder.body()
    assert body["model"] == "qwen/qwen4-35b-a3b"
    assert body["max_tokens"] == 64 and body["temperature"] == 0.0
    assert body["seed"] == 7 and body["logprobs"] is True
    assert body["usage"] == {"include": True}
    assert body["provider"] == {"require_parameters": True}
    assert body["reasoning"] == {"enabled": False}
    assert "tools" not in body
    assert KEY not in repr(client)


def test_openrouter_tool_calls_and_messages() -> None:
    raw_call = {
        "id": "call_abc",
        "type": "function",
        "function": {"name": "search_target", "arguments": '{"query": "EGFR"}'},
    }
    body = _or_body(content=None, tool_calls=[raw_call])
    body["choices"][0].pop("logprobs")
    del body["usage"]["cost"]
    recorder = Recorder(httpx.Response(200, json=body))
    client = _openrouter(recorder)
    result = client.chat([{"role": "user", "content": "x"}], TOOLS, seed=None)
    payload = recorder.body()
    assert payload["tools"] == TOOLS
    assert "seed" not in payload and "logprobs" not in payload
    assert "provider" not in payload and "reasoning" not in payload
    assert result.text == "" and result.logprobs is None and result.cost_usd is None
    assert result.tool_calls == [
        ToolCall(id="call_abc", name="search_target", arguments={"query": "EGFR"})
    ]
    message = client.assistant_message(result)
    assert message["tool_calls"][0]["function"]["arguments"] == '{"query": "EGFR"}'
    assert message["tool_calls"][0]["type"] == "function"
    assert client.tool_message(result.tool_calls[0], "ok") == {
        "role": "tool",
        "tool_call_id": "call_abc",
        "content": "ok",
    }
    assert client.assistant_message(ChatResult(text="a")) == {
        "role": "assistant",
        "content": "a",
    }
    client.close()


def test_openrouter_retries_transient_failures() -> None:
    recorder = Recorder(
        httpx.Response(429, headers={"retry-after": "3"}, text="slow down"),
        httpx.Response(502, text="bad gateway"),
        httpx.ConnectError("reset"),
        httpx.Response(200, text="not json"),
        httpx.Response(200, json=_or_body(content="ok")),
    )
    client = _openrouter(recorder)
    result = client.chat([{"role": "user", "content": "x"}])
    assert result.text == "ok"
    assert result.retries == 4
    assert client.sleeps == [3.0, 4.0, 8.0, 16.0]  # type: ignore[attr-defined]


def test_openrouter_gives_up_after_five_retries() -> None:
    recorder = Recorder(*[httpx.Response(503, text="down")] * 6)
    client = _openrouter(recorder)
    with pytest.raises(LLMError, match="after 5 retries") as info:
        client.chat([{"role": "user", "content": "x"}])
    assert info.value.retries == 5
    assert len(recorder.requests) == 6


def test_openrouter_does_not_retry_client_errors() -> None:
    recorder = Recorder(
        httpx.Response(400, text="bad request"),
        httpx.Response(200, json={"error": {"message": "no endpoints"}}),
    )
    client = _openrouter(recorder)
    with pytest.raises(LLMError, match="HTTP 400"):
        client.chat([{"role": "user", "content": "x"}])
    with pytest.raises(LLMError, match="no endpoints"):
        client.chat([{"role": "user", "content": "x"}])
    assert len(recorder.requests) == 2


def test_openrouter_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(OPENROUTER_KEY_ENV, raising=False)
    with pytest.raises(LLMError, match=OPENROUTER_KEY_ENV):
        OpenRouterClient("m")
    monkeypatch.setenv(OPENROUTER_KEY_ENV, KEY)
    config = ModelConfig(id="x", provider="openrouter", model="m")
    client = make_client(config)
    assert isinstance(client, OpenRouterClient)
    assert KEY not in repr(client)


def _ollama(recorder: Recorder, **kwargs: Any) -> OllamaClient:
    return OllamaClient(
        "qwen3.5:9b",
        transport=httpx.MockTransport(recorder),
        sleep=lambda s: None,
        **kwargs,
    )


def test_ollama_chat_payload_and_parsing() -> None:
    reply = {
        "model": "qwen3.5:9b",
        "message": {
            "role": "assistant",
            "content": '{"answer": "up"}',
            "thinking": "hmm",
            "tool_calls": [
                {"function": {"name": "search_target", "arguments": {"query": "X"}}}
            ],
        },
        "prompt_eval_count": 200,
        "eval_count": 12,
        "done_reason": "stop",
        "logprobs": [{"token": '{"', "logprob": -0.01}, {"token": "x"}],
    }
    recorder = Recorder(httpx.Response(200, json=reply))
    client = _ollama(recorder, think=False, num_ctx=8192, keep_alive="1m")
    result = client.chat(
        [{"role": "user", "content": "q"}], TOOLS, max_tokens=99, logprobs=True
    )
    body = recorder.body()
    assert recorder.requests[0].url.path == "/api/chat"
    assert body["think"] is False and body["keep_alive"] == "1m"
    assert body["stream"] is False and body["logprobs"] is True
    assert body["options"] == {
        "temperature": 0.0,
        "num_ctx": 8192,
        "num_predict": 99,
        "seed": 0,
    }
    assert body["tools"] == TOOLS
    assert result.text == '{"answer": "up"}' and result.reasoning == "hmm"
    assert result.usage.prompt_tokens == 200 and result.usage.completion_tokens == 12
    assert result.cost_usd == 0.0 and result.provider == "ollama"
    assert result.finish_reason == "stop"
    assert result.logprobs is not None and len(result.logprobs) == 1
    assert result.tool_calls[0].id == "call_0"
    message = client.assistant_message(result)
    assert message["tool_calls"][0]["function"]["arguments"] == {"query": "X"}
    assert client.tool_message(result.tool_calls[0], "res") == {
        "role": "tool",
        "tool_name": "search_target",
        "content": "res",
    }
    assert client.assistant_message(ChatResult(text="t"))["content"] == "t"


def test_ollama_defaults_retry_and_unload() -> None:
    recorder = Recorder(
        httpx.ReadTimeout("slow"),
        httpx.Response(500, text="model load failed"),
        httpx.Response(200, json={"message": {"content": "hi"}}),
        httpx.Response(200, json={}),
    )
    client = _ollama(recorder, think=None)
    result = client.chat([{"role": "user", "content": "q"}], seed=None)
    body = recorder.body()
    assert "think" not in body and "tools" not in body and "logprobs" not in body
    assert "seed" not in body["options"]
    assert result.retries == 2 and result.logprobs is None
    assert result.model == "qwen3.5:9b"
    client.close()
    assert recorder.body() == {"model": "qwen3.5:9b", "keep_alive": 0}


def test_ollama_unload_failure_is_logged() -> None:
    recorder = Recorder(httpx.ConnectError("down"))
    _ollama(recorder).close()
    assert len(recorder.requests) == 1


def test_ollama_model_info() -> None:
    tags = {
        "models": [
            {"name": "other:1b", "digest": "x"},
            {
                "name": "qwen3.5:9b",
                "model": "qwen3.5:9b",
                "digest": "abc123",
                "size": 6600000000,
                "details": {"quantization_level": "Q4_K_M"},
            },
        ]
    }
    client = _ollama(Recorder(httpx.Response(200, json=tags)))
    info = client.model_info()
    assert info["digest"] == "abc123"
    assert info["details"] == {"quantization_level": "Q4_K_M"}
    assert (
        _ollama(Recorder(httpx.Response(200, json={"models": []}))).model_info() == {}
    )
    assert _ollama(Recorder(httpx.Response(500))).model_info() == {}


def test_parse_tool_call_variants() -> None:
    bad = parse_tool_call({"function": {"name": "f", "arguments": "{oops"}}, 2)
    assert bad.id == "call_2" and bad.arguments == {}
    assert bad.parse_error and "invalid JSON" in bad.parse_error
    listed = parse_tool_call({"function": {"name": "f", "arguments": "[1]"}}, 0)
    assert listed.parse_error == "arguments must be a JSON object"
    empty = parse_tool_call({"id": "c", "function": {"name": "f", "arguments": " "}}, 0)
    assert empty.arguments == {} and empty.parse_error is None


def test_usage_addition() -> None:
    total = Usage(prompt_tokens=1, completion_tokens=2) + Usage(
        prompt_tokens=3, completion_tokens=4, reasoning_tokens=1
    )
    assert total == Usage(prompt_tokens=4, completion_tokens=6, reasoning_tokens=1)


def test_models_config(tmp_path: Path) -> None:
    models = load_models(ROOT / "configs" / "models.yaml")
    assert set(models) == {"qwen4-35b-a3b", "qwen3.5-9b"}
    cloud, local = models["qwen4-35b-a3b"], models["qwen3.5-9b"]
    assert cloud.provider == "openrouter" and local.provider == "ollama"
    assert cloud.max_tokens == local.max_tokens
    assert cloud.temperature == local.temperature == 0.0
    assert local.think is False and cloud.reasoning == {"enabled": False}
    assert isinstance(make_client(local), OllamaClient)
    duplicate = tmp_path / "models.yaml"
    duplicate.write_text(
        "models:\n"
        "  - {id: a, provider: ollama, model: m}\n"
        "  - {id: a, provider: ollama, model: n}\n"
    )
    with pytest.raises(ValueError, match="Duplicate"):
        load_models(duplicate)
