"""Provider-agnostic chat clients: OpenRouter (cloud) and Ollama (local).

Both clients implement :class:`ChatClient` and return a :class:`ChatResult`
with the text, tool calls, token usage, cost, wall-clock latency, the model
and provider that actually served the request, and token logprobs when the
backend returns them.

- :class:`OpenRouterClient` calls the OpenAI-compatible
  ``/api/v1/chat/completions`` endpoint. The API key is read from
  ``OPENROUTER_API_KEY`` and only ever placed in the request header; it is
  never logged or written to disk. Cost is OpenRouter's ``usage.cost`` (USD).
- :class:`OllamaClient` calls the native ``/api/chat`` endpoint, which
  exposes ``num_ctx``, ``keep_alive`` and ``think``. Cost is 0; tokens come
  from ``prompt_eval_count`` and ``eval_count``.

Retries follow PROTOCOL.md section 8: only on transport errors, timeouts,
HTTP 429 and 5xx, at most 5 with exponential backoff, never on content.
Model settings live in ``configs/models.yaml`` (:func:`load_models`).
"""

import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field

from targetbench.logging import get_logger

logger = get_logger(__name__)

Message = dict[str, Any]
ToolSchema = dict[str, Any]
Provider = Literal["openrouter", "ollama"]

OPENROUTER_URL = "https://openrouter.ai/api/v1"
OPENROUTER_KEY_ENV = "OPENROUTER_API_KEY"
OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODELS_CONFIG = Path("configs/models.yaml")
# PROTOCOL.md section 8: up to 5 retries with exponential backoff.
RETRY_DELAYS_S = (2.0, 4.0, 8.0, 16.0, 32.0)
MAX_RETRY_AFTER_S = 120.0


class LLMError(RuntimeError):
    """A request that failed for good (non-transient, or retries exhausted).

    Parameters
    ----------
    message : str
        Description of the failure (never contains credentials).
    retries : int
        Retries spent before giving up.
    """

    def __init__(self, message: str, retries: int = 0) -> None:
        """Store the message and the number of retries spent."""
        super().__init__(message)
        self.retries = retries


class _TransientError(Exception):
    """Internal: a failure worth retrying (429, 5xx, transport)."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class ToolCall(BaseModel):
    """One tool invocation requested by the model.

    Attributes
    ----------
    id : str
        Call id (synthesised as ``call_<i>`` when the backend gives none).
    name : str
        Tool name.
    arguments : dict
        Parsed JSON arguments (empty when malformed).
    parse_error : str or None
        Why the arguments could not be parsed, if they could not.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    parse_error: str | None = None


class TokenLogprob(BaseModel):
    """Log probability of one generated token.

    Attributes
    ----------
    token : str
        Token text.
    logprob : float
        Natural-log probability.
    """

    model_config = ConfigDict(frozen=True)

    token: str
    logprob: float


class Usage(BaseModel):
    """Token counts of one request (or the sum over several).

    Attributes
    ----------
    prompt_tokens : int
        Input tokens.
    completion_tokens : int
        Output tokens, reasoning included.
    reasoning_tokens : int
        Output tokens spent on reasoning, when reported.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        """Sum two usages."""
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
        )


class ChatResult(BaseModel):
    """One assistant turn plus accounting.

    Attributes
    ----------
    text : str
        Assistant content.
    reasoning : str
        Reasoning / thinking text returned separately, if any.
    tool_calls : list[ToolCall]
        Requested tool calls.
    usage : Usage
        Token counts.
    cost_usd : float or None
        Cost reported by the provider (OpenRouter ``usage.cost``); 0 for
        local models; ``None`` when the provider did not report it.
    latency_s : float
        Wall-clock time of the request, retries included.
    model : str
        Model id returned by the backend.
    provider : str
        Backend (``ollama``) or upstream provider name (OpenRouter).
    logprobs : list[TokenLogprob] or None
        Logprobs of the content tokens, when available.
    finish_reason : str
        Raw finish / done reason.
    retries : int
        Transient failures retried for this turn.
    """

    text: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    cost_usd: float | None = None
    latency_s: float = 0.0
    model: str = ""
    provider: str = ""
    logprobs: list[TokenLogprob] | None = None
    finish_reason: str = ""
    retries: int = 0


class ChatClient(Protocol):
    """Anything that can produce the next assistant turn."""

    provider: str
    model: str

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
        """Return the next assistant turn."""
        ...  # pragma: no cover

    def assistant_message(self, result: ChatResult) -> Message:
        """Assistant message to append to the history (tool calls included)."""
        ...  # pragma: no cover

    def tool_message(self, call: ToolCall, content: str) -> Message:
        """Message returning a tool result to the model."""
        ...  # pragma: no cover

    def close(self) -> None:
        """Release resources (connections; local model memory)."""
        ...  # pragma: no cover


def parse_tool_call(raw: Mapping[str, Any], index: int) -> ToolCall:
    """Normalise a raw tool call; arguments may be a dict or a JSON string.

    Parameters
    ----------
    raw : Mapping[str, Any]
        Tool call as returned by the backend (OpenAI or Ollama shape).
    index : int
        Position in the turn, used to synthesise a missing id.

    Returns
    -------
    ToolCall
        Parsed call; malformed arguments are kept in ``parse_error``.
    """
    function = raw.get("function") or {}
    arguments: Any = function.get("arguments", {})
    error = None
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError as exc:
            error, arguments = f"invalid JSON arguments: {exc}", {}
    if not isinstance(arguments, dict):
        error, arguments = "arguments must be a JSON object", {}
    return ToolCall(
        id=str(raw.get("id") or f"call_{index}"),
        name=str(function.get("name", "")),
        arguments=arguments,
        parse_error=error,
    )


def _retry_after(response: httpx.Response) -> float | None:
    """Seconds requested by a ``Retry-After`` header, if numeric."""
    value = response.headers.get("retry-after")
    try:
        return min(float(value), MAX_RETRY_AFTER_S) if value else None
    except ValueError:
        return None


class _HttpBackend:
    """Shared POST-with-retry logic of both clients."""

    provider: str = ""
    model: str = ""

    def __init__(
        self,
        http: httpx.Client,
        retry_delays_s: Sequence[float],
        sleep: Callable[[float], None],
    ) -> None:
        self._http = http
        self.retry_delays_s = tuple(retry_delays_s)
        self._sleep = sleep

    def _post_once(self, path: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """POST once; raise :class:`_TransientError` on retryable failures."""
        try:
            response = self._http.post(path, json=payload)
        except httpx.TransportError as exc:
            raise _TransientError(f"{type(exc).__name__}: {exc}") from exc
        status = response.status_code
        if status == 429 or status >= 500:
            raise _TransientError(
                f"HTTP {status}: {response.text[:200]}", _retry_after(response)
            )
        if status >= 400:
            raise LLMError(f"HTTP {status}: {response.text[:500]}")
        try:
            data: dict[str, Any] = response.json()
        except ValueError as exc:
            raise _TransientError(f"invalid JSON body: {exc}") from exc
        return data

    def _post(
        self, path: str, payload: Mapping[str, Any]
    ) -> tuple[dict[str, Any], int]:
        """POST with backoff; return the body and the retries spent.

        Raises
        ------
        LLMError
            Non-transient failure, or still failing after all retries.
        """
        retries = 0
        for delay in (*self.retry_delays_s, None):
            try:
                return self._post_once(path, payload), retries
            except _TransientError as exc:
                if delay is None:
                    raise LLMError(
                        f"{self.provider} {path} failed after {retries} retries: {exc}",
                        retries,
                    ) from exc
                wait = exc.retry_after if exc.retry_after is not None else delay
                retries += 1
                logger.warning(
                    "%s %s failed (%s), retry %d in %.0fs",
                    self.provider,
                    path,
                    exc,
                    retries,
                    wait,
                )
                self._sleep(wait)
            except LLMError as exc:
                exc.retries = retries
                raise
        raise AssertionError("unreachable")  # pragma: no cover

    def close(self) -> None:
        """Close the HTTP connection pool."""
        self._http.close()


def _openai_logprobs(choice: Mapping[str, Any]) -> list[TokenLogprob] | None:
    """Content logprobs of an OpenAI-style choice, if present."""
    content = (choice.get("logprobs") or {}).get("content")
    if not content:
        return None
    return [
        TokenLogprob(token=str(t.get("token", "")), logprob=float(t["logprob"]))
        for t in content
        if t.get("logprob") is not None
    ]


class OpenRouterClient(_HttpBackend):
    """Client for OpenRouter's OpenAI-compatible chat completions API.

    Parameters
    ----------
    model : str
        OpenRouter model slug, e.g. ``qwen/qwen4-35b-a3b``.
    api_key : str or None
        API key; default ``$OPENROUTER_API_KEY``.
    provider_routing : Mapping or None
        OpenRouter ``provider`` object (order, allow_fallbacks,
        require_parameters, quantizations, ...), sent as is.
    reasoning : Mapping or None
        OpenRouter ``reasoning`` object (e.g. ``{"enabled": false}``); not
        sent when ``None`` (provider default).
    base_url : str
        API root.
    timeout_s : float
        Per-request timeout.
    transport : httpx.BaseTransport or None
        Injectable transport (tests).
    retry_delays_s : Sequence[float]
        Backoff before each retry.
    sleep : Callable[[float], None]
        Sleep function (injectable for tests).

    Raises
    ------
    LLMError
        No API key available.
    """

    provider = "openrouter"

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        provider_routing: Mapping[str, Any] | None = None,
        reasoning: Mapping[str, Any] | None = None,
        base_url: str = OPENROUTER_URL,
        timeout_s: float = 300.0,
        transport: httpx.BaseTransport | None = None,
        retry_delays_s: Sequence[float] = RETRY_DELAYS_S,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Create the client; the key goes only into the request header."""
        key = api_key or os.environ.get(OPENROUTER_KEY_ENV)
        if not key:
            raise LLMError(f"Set {OPENROUTER_KEY_ENV} to use OpenRouter models")
        http = httpx.Client(
            base_url=base_url,
            timeout=timeout_s,
            transport=transport,
            headers={
                "Authorization": f"Bearer {key}",
                "X-Title": "targetbench-agent",
            },
        )
        super().__init__(http, retry_delays_s, sleep)
        self.model = model
        self.provider_routing = dict(provider_routing or {})
        self.reasoning = dict(reasoning) if reasoning is not None else None

    def __repr__(self) -> str:
        """Representation without credentials."""
        return f"OpenRouterClient(model={self.model!r})"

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
        """Return the next assistant turn (non-streaming).

        Parameters
        ----------
        messages : Sequence[Message]
            OpenAI-format conversation.
        tools : Sequence[ToolSchema] or None
            OpenAI-format function tools.
        max_tokens : int
            Output cap (reasoning included).
        temperature : float
            Sampling temperature.
        seed : int or None
            Sampling seed (where supported).
        logprobs : bool
            Request content-token logprobs.

        Returns
        -------
        ChatResult
            Parsed turn with usage and ``usage.cost``.

        Raises
        ------
        LLMError
            Request failed for good, or the body carries an error.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
            # Legacy switch for usage accounting; harmless where it is the
            # default, needed where it is not.
            "usage": {"include": True},
        }
        if seed is not None:
            payload["seed"] = seed
        if tools:
            payload["tools"] = list(tools)
        if logprobs:
            payload["logprobs"] = True
        if self.provider_routing:
            payload["provider"] = self.provider_routing
        if self.reasoning is not None:
            payload["reasoning"] = self.reasoning
        start = time.perf_counter()
        data, retries = self._post("/chat/completions", payload)
        latency = time.perf_counter() - start
        choices = data.get("choices") or []
        if not choices:
            error = data.get("error") or {}
            raise LLMError(
                f"openrouter returned no choices: {error.get('message', data)!s:.300}",
                retries,
            )
        choice = choices[0]
        message = choice.get("message") or {}
        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        cost = usage.get("cost")
        return ChatResult(
            text=message.get("content") or "",
            reasoning=message.get("reasoning") or "",
            tool_calls=[
                parse_tool_call(c, i)
                for i, c in enumerate(message.get("tool_calls") or [])
            ],
            usage=Usage(
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
                reasoning_tokens=int(details.get("reasoning_tokens") or 0),
            ),
            cost_usd=float(cost) if cost is not None else None,
            latency_s=latency,
            model=str(data.get("model") or self.model),
            provider=str(data.get("provider") or ""),
            logprobs=_openai_logprobs(choice),
            finish_reason=str(
                choice.get("finish_reason") or choice.get("native_finish_reason") or ""
            ),
            retries=retries,
        )

    def assistant_message(self, result: ChatResult) -> Message:
        """OpenAI-format assistant message (arguments as JSON strings).

        Parameters
        ----------
        result : ChatResult
            Turn to append.

        Returns
        -------
        Message
            Assistant message.
        """
        message: Message = {"role": "assistant", "content": result.text}
        if result.tool_calls:
            message["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for c in result.tool_calls
            ]
        return message

    def tool_message(self, call: ToolCall, content: str) -> Message:
        """OpenAI-format tool result message.

        Parameters
        ----------
        call : ToolCall
            Call being answered.
        content : str
            Tool output.

        Returns
        -------
        Message
            ``role: tool`` message keyed by the call id.
        """
        return {"role": "tool", "tool_call_id": call.id, "content": content}


class OllamaClient(_HttpBackend):
    """Client for Ollama's native ``/api/chat`` endpoint.

    The native API is used instead of the OpenAI-compatible one because it
    exposes ``num_ctx`` (Ollama silently truncates beyond it), ``keep_alive``
    and ``think``.

    Parameters
    ----------
    model : str
        Ollama model tag, e.g. ``qwen3.5:9b``.
    think : bool, str or None
        Ollama ``think`` setting; ``None`` leaves the model default.
    num_ctx : int
        Context window.
    keep_alive : str
        How long Ollama keeps the model loaded between requests.
    base_url : str
        Server URL.
    timeout_s : float
        Per-request timeout.
    transport : httpx.BaseTransport or None
        Injectable transport (tests).
    retry_delays_s : Sequence[float]
        Backoff before each retry.
    sleep : Callable[[float], None]
        Sleep function (injectable for tests).
    """

    provider = "ollama"

    def __init__(
        self,
        model: str,
        *,
        think: bool | str | None = False,
        num_ctx: int = 16384,
        keep_alive: str = "2m",
        base_url: str = OLLAMA_URL,
        timeout_s: float = 600.0,
        transport: httpx.BaseTransport | None = None,
        retry_delays_s: Sequence[float] = RETRY_DELAYS_S,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Create the client (no proxy for localhost)."""
        http = httpx.Client(
            base_url=base_url, timeout=timeout_s, trust_env=False, transport=transport
        )
        super().__init__(http, retry_delays_s, sleep)
        self.model = model
        self.think = think
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive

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
        """Return the next assistant turn (non-streaming).

        Parameters
        ----------
        messages : Sequence[Message]
            Conversation.
        tools : Sequence[ToolSchema] or None
            OpenAI-format function tools.
        max_tokens : int
            Output cap (``num_predict``, thinking included).
        temperature : float
            Sampling temperature.
        seed : int or None
            Sampling seed.
        logprobs : bool
            Request token logprobs.

        Returns
        -------
        ChatResult
            Parsed turn; cost 0.
        """
        options: dict[str, Any] = {
            "temperature": temperature,
            "num_ctx": self.num_ctx,
            "num_predict": max_tokens,
        }
        if seed is not None:
            options["seed"] = seed
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": options,
            "messages": list(messages),
        }
        if self.think is not None:
            payload["think"] = self.think
        if tools:
            payload["tools"] = list(tools)
        if logprobs:
            payload["logprobs"] = True
        start = time.perf_counter()
        data, retries = self._post("/api/chat", payload)
        latency = time.perf_counter() - start
        message = data.get("message") or {}
        raw_logprobs = data.get("logprobs")
        return ChatResult(
            text=message.get("content") or "",
            reasoning=message.get("thinking") or "",
            tool_calls=[
                parse_tool_call(c, i)
                for i, c in enumerate(message.get("tool_calls") or [])
            ],
            usage=Usage(
                prompt_tokens=int(data.get("prompt_eval_count") or 0),
                completion_tokens=int(data.get("eval_count") or 0),
            ),
            cost_usd=0.0,
            latency_s=latency,
            model=str(data.get("model") or self.model),
            provider=self.provider,
            logprobs=[
                TokenLogprob(token=str(t.get("token", "")), logprob=float(t["logprob"]))
                for t in raw_logprobs
                if t.get("logprob") is not None
            ]
            if raw_logprobs
            else None,
            finish_reason=str(data.get("done_reason") or ""),
            retries=retries,
        )

    def assistant_message(self, result: ChatResult) -> Message:
        """Ollama-format assistant message (arguments as objects).

        Parameters
        ----------
        result : ChatResult
            Turn to append.

        Returns
        -------
        Message
            Assistant message.
        """
        message: Message = {"role": "assistant", "content": result.text}
        if result.tool_calls:
            message["tool_calls"] = [
                {"function": {"name": c.name, "arguments": c.arguments}}
                for c in result.tool_calls
            ]
        return message

    def tool_message(self, call: ToolCall, content: str) -> Message:
        """Ollama-format tool result message.

        Parameters
        ----------
        call : ToolCall
            Call being answered.
        content : str
            Tool output.

        Returns
        -------
        Message
            ``role: tool`` message keyed by the tool name.
        """
        return {"role": "tool", "tool_name": call.name, "content": content}

    def model_info(self) -> dict[str, Any]:
        """Digest, size and quantisation of the model from ``/api/tags``.

        Returns
        -------
        dict
            ``name``, ``digest``, ``size`` and ``details`` of the installed
            model, or an empty dict when it is not listed or the server is
            unreachable.
        """
        try:
            response = self._http.get("/api/tags")
            response.raise_for_status()
            models = response.json().get("models") or []
        except (httpx.HTTPError, ValueError):
            return {}
        for entry in models:
            if self.model in (entry.get("name"), entry.get("model")):
                return {k: entry.get(k) for k in ("name", "digest", "size", "details")}
        return {}

    def close(self) -> None:
        """Evict the model from memory, then close the connection pool."""
        try:
            self._http.post(
                "/api/generate", json={"model": self.model, "keep_alive": 0}
            )
        except httpx.HTTPError as exc:
            logger.warning("could not unload %s: %s", self.model, exc)
        super().close()


class ModelConfig(BaseModel):
    """One model entry of ``configs/models.yaml``.

    Attributes
    ----------
    id : str
        Short id used on the command line and in run ids.
    provider : {"openrouter", "ollama"}
        Backend.
    model : str
        Backend model name (OpenRouter slug or Ollama tag).
    max_tokens : int
        Output cap per request, the same across conditions.
    temperature : float
        Sampling temperature (0 per protocol).
    seed : int or None
        Sampling seed where supported.
    logprobs : bool
        Request token logprobs (exploratory calibration).
    think : bool, str or None
        Ollama ``think`` setting.
    num_ctx : int
        Ollama context window.
    keep_alive : str
        Ollama keep-alive between requests.
    reasoning : dict or None
        OpenRouter ``reasoning`` object.
    provider_routing : dict
        OpenRouter ``provider`` routing object.
    base_url : str or None
        Override of the backend URL.
    timeout_s : float
        Per-request timeout.
    pricing : str
        Human-readable pricing note (not used for accounting).
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    provider: Provider
    model: str
    max_tokens: int = Field(default=4096, ge=16)
    temperature: float = 0.0
    seed: int | None = 0
    logprobs: bool = False
    think: bool | str | None = None
    num_ctx: int = Field(default=16384, ge=2048)
    keep_alive: str = "2m"
    reasoning: dict[str, Any] | None = None
    provider_routing: dict[str, Any] = Field(default_factory=dict)
    base_url: str | None = None
    timeout_s: float = 600.0
    pricing: str = ""


def load_models(path: Path = DEFAULT_MODELS_CONFIG) -> dict[str, ModelConfig]:
    """Read model entries from a YAML file.

    Parameters
    ----------
    path : Path, optional
        YAML with a top-level ``models`` list.

    Returns
    -------
    dict[str, ModelConfig]
        Entries by id.

    Raises
    ------
    ValueError
        Duplicate ids.
    """
    raw = yaml.safe_load(path.read_text()) or {}
    models: dict[str, ModelConfig] = {}
    for entry in raw.get("models", []):
        config = ModelConfig.model_validate(entry)
        if config.id in models:
            raise ValueError(f"Duplicate model id {config.id!r} in {path}")
        models[config.id] = config
    return models


def make_client(
    config: ModelConfig, transport: httpx.BaseTransport | None = None
) -> ChatClient:
    """Build the client of a model entry.

    Parameters
    ----------
    config : ModelConfig
        Model entry.
    transport : httpx.BaseTransport or None
        Injectable transport (tests).

    Returns
    -------
    ChatClient
        :class:`OpenRouterClient` or :class:`OllamaClient`.
    """
    if config.provider == "openrouter":
        return OpenRouterClient(
            config.model,
            provider_routing=config.provider_routing,
            reasoning=config.reasoning,
            base_url=config.base_url or OPENROUTER_URL,
            timeout_s=config.timeout_s,
            transport=transport,
        )
    return OllamaClient(
        config.model,
        think=config.think,
        num_ctx=config.num_ctx,
        keep_alive=config.keep_alive,
        base_url=config.base_url or OLLAMA_URL,
        timeout_s=config.timeout_s,
        transport=transport,
    )
