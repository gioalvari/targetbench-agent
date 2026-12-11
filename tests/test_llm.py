"""Tests for the OpenRouter and llama-server chat clients (mocked HTTP)."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from targetbench.llm import (
    OPENROUTER_KEY_ENV,
    ChatResult,
    LlamaServerClient,
    LLMError,
    ModelConfig,
    NominalPrice,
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


class FakeServer:
    """Managed-server stand-in."""

    def __init__(self) -> None:
        self.started = 0
        self.closed = False

    @property
    def url(self) -> str:
        return "http://127.0.0.1:5555"

    def start(self) -> "FakeServer":
        self.started += 1
        return self

    def info(self) -> dict[str, Any]:
        return {"backend": "llama-server", "version": "9860 (fdb1db877)"}

    def close(self) -> None:
        self.closed = True


def _llama(recorder: Recorder, **kwargs: Any) -> LlamaServerClient:
    options: dict[str, Any] = {"server": FakeServer(), **kwargs}
    return LlamaServerClient(
        "Qwen3.5-9B-Q4_K_M",
        transport=httpx.MockTransport(recorder),
        sleep=lambda s: None,
        **options,
    )


def _ls_body(**message: Any) -> dict[str, Any]:
    return {
        "model": "gpt-3.5-turbo",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": "", **message},
                "logprobs": {
                    "content": [
                        {
                            "id": 248058,
                            "token": "<tool_call>",
                            "bytes": [60],
                            "logprob": -0.003,
                            "top_logprobs": [],
                        }
                    ]
                },
            }
        ],
        "usage": {"prompt_tokens": 3855, "completion_tokens": 42},
    }


def test_llama_server_chat_payload_and_parsing() -> None:
    raw_call = {
        "type": "function",
        "id": "VMp65G9dZoO9",
        "function": {"name": "search_target", "arguments": '{"query":"X"}'},
    }
    recorder = Recorder(
        httpx.Response(
            200, json=_ls_body(tool_calls=[raw_call], reasoning_content="hmm")
        )
    )
    client = _llama(recorder, chat_template_kwargs={"enable_thinking": False})
    assert client.server is not None and client.server.started == 1
    result = client.chat(
        [{"role": "user", "content": "q"}], TOOLS, max_tokens=99, logprobs=True
    )
    request = recorder.requests[0]
    assert str(request.url) == "http://127.0.0.1:5555/v1/chat/completions"
    body = recorder.body()
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["max_tokens"] == 99 and body["temperature"] == 0.0
    assert body["seed"] == 0 and body["logprobs"] is True
    assert body["stream"] is False and body["tools"] == TOOLS
    assert result.tool_calls == [
        ToolCall(id="VMp65G9dZoO9", name="search_target", arguments={"query": "X"})
    ]
    assert result.reasoning == "hmm" and result.text == ""
    assert result.usage == Usage(prompt_tokens=3855, completion_tokens=42)
    assert result.cost_usd == 0.0 and result.provider == "llama_server"
    assert result.model == "Qwen3.5-9B-Q4_K_M"
    assert result.finish_reason == "tool_calls"
    assert result.logprobs is not None and result.logprobs[0].token == "<tool_call>"
    message = client.assistant_message(result)
    assert message["tool_calls"][0]["function"]["arguments"] == '{"query": "X"}'
    assert client.tool_message(result.tool_calls[0], "res")["tool_call_id"] == (
        "VMp65G9dZoO9"
    )
    assert client.model_info()["version"] == "9860 (fdb1db877)"
    client.close()
    assert client.server.closed


def test_llama_server_defaults_and_retries() -> None:
    recorder = Recorder(
        httpx.ReadTimeout("slow"),
        httpx.Response(500, text="Failed to parse tool call"),
        httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]}),
    )
    client = _llama(recorder)
    result = client.chat([{"role": "user", "content": "q"}], seed=None)
    body = recorder.body()
    assert "seed" not in body and "tools" not in body and "logprobs" not in body
    assert "chat_template_kwargs" not in body
    assert result.retries == 2 and result.logprobs is None and result.text == "hi"
    assert result.usage == Usage()


def test_llama_server_errors() -> None:
    overflow = {
        "error": {
            "code": 400,
            "message": "request (40012 tokens) exceeds the available context size "
            "(32768 tokens), try increasing it",
            "type": "exceed_context_size_error",
            "n_prompt_tokens": 40012,
            "n_ctx": 32768,
        }
    }
    recorder = Recorder(
        httpx.Response(400, json=overflow),
        httpx.Response(400, text="bad request"),
        httpx.Response(200, json={"choices": []}),
    )
    client = _llama(recorder)
    with pytest.raises(LLMError, match="context overflow: HTTP 400") as info:
        client.chat([{"role": "user", "content": "q"}])
    assert info.value.retries == 0 and len(recorder.requests) == 1
    with pytest.raises(LLMError, match="HTTP 400: bad request"):
        client.chat([{"role": "user", "content": "q"}])
    with pytest.raises(LLMError, match="no choices"):
        client.chat([{"role": "user", "content": "q"}])


def test_llama_server_unmanaged() -> None:
    recorder = Recorder()
    client = LlamaServerClient(
        "m", base_url="http://127.0.0.1:7777", transport=httpx.MockTransport(recorder)
    )
    assert client.server is None
    assert client.model_info() == {
        "backend": "llama-server",
        "base_url": "http://127.0.0.1:7777",
    }
    client.close()
    with pytest.raises(ValueError, match="server or a base_url"):
        LlamaServerClient("m")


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
    big, local = models["qwen4-35b-a3b"], models["qwen3.5-9b"]
    # No model needs an API key (PROTOCOL.md A5).
    assert {m.provider for m in models.values()} == {"llama_server"}
    assert big.max_tokens == local.max_tokens
    assert big.temperature == local.temperature == 0.0
    for model in models.values():
        assert model.chat_template_kwargs == {"enable_thinking": False}
        assert model.server is not None and model.server.sha256
        assert "--no-cache-prompt" in model.server.flags
    assert big.server is not None and local.server is not None
    assert big.server.flags == local.server.flags
    assert big.server.binary.startswith("~/src/llama.cpp-13197/")
    assert local.server.binary == "llama-server"
    assert [f.sha256 for f in big.server.extra_files] == [
        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"
    ]
    assert big.nominal_price is not None and local.nominal_price is None
    assert big.nominal_price.input_usd_per_mtok == 0.024
    assert big.nominal_price.output_usd_per_mtok == 0.144
    assert big.nominal_price.label == "nominal (OpenRouter list price, run locally)"
    built = big.server.build()
    assert built.binary == str(
        Path.home() / "src/llama.cpp-13197/build/bin/llama-server"
    )
    assert built.extra_files[0][0].parent == built.model_file.parent
    unmanaged = local.model_copy(update={"base_url": "http://127.0.0.1:1"})
    client = make_client(unmanaged)
    assert isinstance(client, LlamaServerClient) and client.server is None
    client.close()
    duplicate = tmp_path / "models.yaml"
    duplicate.write_text(
        "models:\n"
        "  - {id: a, provider: openrouter, model: m}\n"
        "  - {id: a, provider: openrouter, model: n}\n"
    )
    with pytest.raises(ValueError, match="Duplicate"):
        load_models(duplicate)
    with pytest.raises(ValueError, match="needs 'server' or 'base_url'"):
        ModelConfig(id="x", provider="llama_server", model="m")


def test_nominal_price() -> None:
    price = NominalPrice(input_usd_per_mtok=0.024, output_usd_per_mtok=0.144)
    assert price.label == "nominal"
    assert price.cost(1_000_000, 0) == pytest.approx(0.024)
    assert price.cost(1000, 500) == pytest.approx((24 + 72) / 1e6)
    config = ModelConfig.model_validate(
        {
            "id": "x",
            "provider": "llama_server",
            "model": "m",
            "base_url": "http://127.0.0.1:1",
            "nominal_price": {"input_usd_per_mtok": 1, "output_usd_per_mtok": 2},
        }
    )
    assert config.nominal_price is not None
    assert config.model_dump(mode="json")["nominal_price"]["output_usd_per_mtok"] == 2
    with pytest.raises(ValueError):
        NominalPrice(input_usd_per_mtok=-1, output_usd_per_mtok=0)


def test_make_client_starts_the_configured_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeServer()
    monkeypatch.setattr(
        "targetbench.llama_server.ServerConfig.build", lambda self: fake
    )
    local = load_models(ROOT / "configs" / "models.yaml")["qwen3.5-9b"]
    client = make_client(local)
    assert isinstance(client, LlamaServerClient) and client.server is fake
    assert fake.started == 1
    client.close()
    assert fake.closed
