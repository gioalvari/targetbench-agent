"""Tests for the managed llama-server process (mocked subprocess and HTTP)."""

import hashlib
import subprocess
from pathlib import Path
from typing import IO, Any

import httpx
import pytest

from targetbench import llama_server as ls

VERSION_TEXT = "version: 9860 (fdb1db877)\nbuilt with AppleClang for Darwin arm64\n"


class FakeProcess:
    """Stand-in for ``subprocess.Popen``."""

    def __init__(self, exit_code: int | None = None, hang: bool = False) -> None:
        self.exit_code = exit_code
        self.hang = hang
        self.calls: list[str] = []

    def poll(self) -> int | None:
        return self.exit_code

    def terminate(self) -> None:
        self.calls.append("terminate")

    def kill(self) -> None:
        self.calls.append("kill")
        self.hang = False

    def wait(self, timeout: float | None = None) -> int:
        self.calls.append("wait")
        if self.hang:
            raise subprocess.TimeoutExpired("llama-server", timeout or 0)
        self.exit_code = 0
        return 0


class FakePopen:
    """Records the argv and returns a scripted process."""

    def __init__(self, process: FakeProcess, log: bytes = b"") -> None:
        self.process = process
        self.log = log
        self.argv: list[str] = []
        self.kwargs: dict[str, Any] = {}

    def __call__(self, argv: list[str], **kwargs: Any) -> FakeProcess:
        self.argv, self.kwargs = argv, kwargs
        stdout: IO[bytes] = kwargs["stdout"]
        stdout.write(self.log)
        return self.process


@pytest.fixture
def binary(tmp_path: Path) -> Path:
    path = tmp_path / "llama-server"
    path.write_text(f"#!/bin/sh\nprintf '{VERSION_TEXT}' >&2\n")
    path.chmod(0o755)
    return path


@pytest.fixture
def model(tmp_path: Path) -> Path:
    path = tmp_path / "m.gguf"
    path.write_bytes(b"GGUF-test")
    return path


def _health(*codes: int) -> httpx.Client:
    sequence = list(codes)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/health"
        code = sequence.pop(0) if len(sequence) > 1 else sequence[0]
        if code == 0:
            raise httpx.ConnectError("refused")
        return httpx.Response(code, json={"status": "ok"})

    return httpx.Client(transport=httpx.MockTransport(handler))


def _server(
    model: Path, binary: Path, popen: FakePopen, **kwargs: Any
) -> ls.LlamaServer:
    return ls.LlamaServer(
        model,
        binary=str(binary),
        flags=["--ctx-size", "32768"],
        hf_repo="org/repo",
        hf_revision="abc",
        popen=popen,
        sleep=lambda s: None,
        **kwargs,
    )


def test_helpers(model: Path, binary: Path, tmp_path: Path) -> None:
    assert 0 < ls.available_port() < 65536
    assert ls.file_sha256(model) == hashlib.sha256(b"GGUF-test").hexdigest()
    assert ls.server_version(str(binary)) == "9860 (fdb1db877)"
    new = tmp_path / "new"
    new.write_text(
        "#!/bin/sh\necho 'ggml_metal_init: found device'\n"
        "echo 'version: 1.1.1-dev (build 13197, commit 3118aeab4)'\n"
        "echo 'built with AppleClang 17.0.0.17000603 for Darwin arm64'\n"
    )
    new.chmod(0o755)
    assert ls.server_version(str(new)) == "13197 (3118aeab4)"
    odd = tmp_path / "odd"
    odd.write_text("#!/bin/sh\necho 'llama build seven'\n")
    odd.chmod(0o755)
    assert ls.server_version(str(odd)) == "llama build seven"
    empty = tmp_path / "empty"
    empty.write_text("#!/bin/sh\n")
    empty.chmod(0o755)
    assert ls.server_version(str(empty)) == "unknown"


def test_start_info_and_close(model: Path, binary: Path) -> None:
    popen = FakePopen(FakeProcess())
    server = _server(model, binary, popen, http=_health(0, 503, 200))
    with pytest.raises(ls.LlamaServerError, match="not running"):
        _ = server.url
    with server:
        assert server.url.startswith("http://127.0.0.1:")
        argv = popen.argv
        assert argv[0] == str(binary) and argv[1:3] == ["--model", str(model)]
        assert argv[3:5] == ["--host", "127.0.0.1"] and argv[5] == "--port"
        assert argv[7:] == ["--ctx-size", "32768"]
        assert popen.kwargs["start_new_session"] is True
        assert server.start() is server  # idempotent
        info = server.info()
        assert info["version"] == "9860 (fdb1db877)"
        assert info["sha256"] == ls.file_sha256(model)
        assert info["hf_repo"] == "org/repo" and info["hf_revision"] == "abc"
        assert info["flags"] == ["--ctx-size", "32768"]
        assert info["model_file"] == str(model) and info["load_s"] is not None
        assert "--port" not in info["flags"]
    assert popen.process.calls == ["terminate", "wait"]
    assert server.process is None
    server.close()  # second close is a no-op


def test_close_kills_a_hung_server(model: Path, binary: Path) -> None:
    process = FakeProcess(hang=True)
    server = _server(model, binary, FakePopen(process), http=_health(200)).start()
    server.close()
    assert process.calls == ["terminate", "wait", "kill", "wait"]


def test_start_failures(model: Path, binary: Path, tmp_path: Path) -> None:
    exited = FakePopen(FakeProcess(exit_code=1), log=b"line 1\nerror: bad flag\n")
    with pytest.raises(ls.LlamaServerError, match="code 1:\nline 1\nerror: bad flag"):
        _server(model, binary, exited, http=_health(503)).start()
    slow = _server(
        model, binary, FakePopen(FakeProcess()), http=_health(503), startup_timeout_s=0
    )
    with pytest.raises(ls.LlamaServerError, match="not ready"):
        slow.start()
    assert slow.process is None
    with pytest.raises(ls.LlamaServerError, match="not found; install"):
        _server(model, tmp_path / "nope", FakePopen(FakeProcess())).start()
    with pytest.raises(ls.LlamaServerError, match="download it"):
        _server(tmp_path / "missing.gguf", binary, FakePopen(FakeProcess())).start()
    wrong = _server(model, binary, FakePopen(FakeProcess()), sha256="0" * 64)
    with pytest.raises(ls.LlamaServerError, match="expected 0000"):
        wrong.start()


def test_server_config_build(model: Path) -> None:
    config = ls.ServerConfig(
        model_file=str(model), sha256="s", hf_repo="r", flags=["--embedding"]
    )
    server = config.build()
    assert server.model_file == model and server.flags == ["--embedding"]
    assert server.sha256 == "s" and server.binary == ls.DEFAULT_BINARY
    assert ls.ServerConfig(model_file="~/x.gguf").build().model_file == (
        Path.home() / "x.gguf"
    )
    with pytest.raises(ValueError):
        ls.ServerConfig.model_validate({"model_file": "x", "port": 1})


def test_binary_path_with_tilde(model: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert ls.expand_binary("llama-server") == "llama-server"
    assert ls.expand_binary("/opt/x/llama-server") == "/opt/x/llama-server"
    assert ls.expand_binary("~/src/b/llama-server") == str(
        Path.home() / "src/b/llama-server"
    )
    home = model.parent / "home"
    (home / "bin").mkdir(parents=True)
    exe = home / "bin" / "llama-server"
    exe.write_text(f"#!/bin/sh\nprintf '{VERSION_TEXT}'\n")
    exe.chmod(0o755)
    monkeypatch.setenv("HOME", str(home))
    config = ls.ServerConfig(model_file=str(model), binary="~/bin/llama-server")
    server = config.build()
    assert server.binary == str(exe)
    popen = FakePopen(FakeProcess())
    server._popen, server._http = popen, _health(200)
    server._sleep = lambda s: None
    with server:
        assert popen.argv[0] == str(exe)
        assert server.info()["binary"] == str(exe)


def test_multi_file_gguf(model: Path, binary: Path, tmp_path: Path) -> None:
    table = tmp_path / "m-00002-of-00002.gguf"
    table.write_bytes(b"table")
    digest = hashlib.sha256(b"table").hexdigest()
    config = ls.ServerConfig(
        model_file=str(model),
        binary=str(binary),
        extra_files=[ls.ExtraFile(file=str(table), sha256=digest)],
    )
    server = config.build()
    assert server.extra_files == [(table, digest)]
    assert server.info()["extra_files"] == [{"file": str(table), "sha256": digest}]
    popen = FakePopen(FakeProcess())
    server._popen, server._http = popen, _health(200)
    server._sleep = lambda s: None
    with server:
        assert server.info()["extra_files"] == [{"file": str(table), "sha256": digest}]
        assert str(table) not in popen.argv  # llama.cpp finds it by name
    wrong = _server(
        model, binary, FakePopen(FakeProcess()), extra_files=[(table, "0" * 64)]
    )
    with pytest.raises(ls.LlamaServerError, match="expected 0000"):
        wrong.start()
    missing = _server(
        model,
        binary,
        FakePopen(FakeProcess()),
        extra_files=[(tmp_path / "gone.gguf", None)],
    )
    with pytest.raises(ls.LlamaServerError, match="gone.gguf not found"):
        missing.start()
    unchecked = _server(
        model,
        binary,
        FakePopen(FakeProcess()),
        extra_files=[(table, None)],
        http=_health(200),
    )
    with unchecked:
        assert unchecked.info()["extra_files"][0]["sha256"] == digest
