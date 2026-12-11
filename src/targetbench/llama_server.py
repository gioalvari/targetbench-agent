"""Managed llama.cpp ``llama-server`` processes (chat and embeddings).

:class:`LlamaServer` starts ``llama-server`` on ``127.0.0.1`` and an
ephemeral port with a pinned GGUF file, waits until ``GET /health`` answers
200, and stops the process on :meth:`LlamaServer.close` (SIGTERM, then
SIGKILL). Before starting, the GGUF's sha256 is checked against the pinned
value, so a run cannot silently use another file; the other files of a
multi-file GGUF (``-00002-of-00002.gguf``, ...), which llama.cpp loads from
the first file's directory, are checked the same way. A binary given as a
path may start with ``~``, so a model can use its own ``llama-server`` build.
:meth:`LlamaServer.info`
returns the provenance recorded in ``run.json`` and ``index.json``: binary,
build (``llama-server --version``), model file(s), sha256, Hugging Face repo
and revision, and the flags (port excluded, so the record is stable across
restarts).

The server log goes to a temporary file whose tail is quoted when the
server fails to start.
"""

import hashlib
import re
import shutil
import socket
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import IO, Any, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field

from targetbench.logging import get_logger

logger = get_logger(__name__)

DEFAULT_BINARY = "llama-server"
HOST = "127.0.0.1"
STARTUP_TIMEOUT_S = 300.0
HEALTH_POLL_S = 0.25
STOP_TIMEOUT_S = 15.0
# ``version: 9860 (fdb1db877)`` (older builds) or
# ``version: 1.1.1-dev (build 13197, commit 3118aeab4)`` (newer builds).
_VERSION_RE = re.compile(
    r"version:\s*(?:\S+\s*\(build\s+(?P<build>\d+),\s*commit\s+(?P<commit>[0-9a-f]+)\)"
    r"|(?P<old_build>\S+)\s*\((?P<old_commit>[0-9a-f]+)\))"
)
_HASH_CHUNK = 1 << 24


class LlamaServerError(RuntimeError):
    """``llama-server`` could not be found, verified or started."""


class ManagedServer(Protocol):
    """What clients need from a server they own (real or fake)."""

    @property
    def url(self) -> str:
        """Base URL."""
        ...  # pragma: no cover

    def start(self) -> "ManagedServer":
        """Start (idempotent) and wait until ready."""
        ...  # pragma: no cover

    def info(self) -> dict[str, Any]:
        """Provenance."""
        ...  # pragma: no cover

    def close(self) -> None:
        """Stop."""
        ...  # pragma: no cover


def available_port() -> int:
    """Reserve and return an ephemeral TCP port on 127.0.0.1.

    Returns
    -------
    int
        A port that was free when checked.
    """
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        return int(listener.getsockname()[1])


def file_sha256(path: Path) -> str:
    """Hex sha256 of a (possibly large) file.

    Parameters
    ----------
    path : Path
        File to hash.

    Returns
    -------
    str
        Lower-case hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _check_file(path: Path, expected: str | None) -> str:
    """Return the sha256 of a model file, checking it against ``expected``."""
    if not path.is_file():
        raise LlamaServerError(f"model file {path} not found; download it (see README)")
    actual = file_sha256(path)
    if expected and actual != expected:
        raise LlamaServerError(f"{path} has sha256 {actual}, expected {expected}")
    return actual


def server_version(binary: str) -> str:
    """Build of a ``llama-server`` binary, e.g. ``9860 (fdb1db877)``.

    Both ``--version`` formats are understood: ``version: 9860 (fdb1db877)``
    and ``version: 1.1.1-dev (build 13197, commit 3118aeab4)``.

    Parameters
    ----------
    binary : str
        Resolved path of the binary.

    Returns
    -------
    str
        ``<build> (<commit>)``, or the raw first line when the format is
        unknown.
    """
    done = subprocess.run(
        [binary, "--version"], capture_output=True, text=True, timeout=30, check=False
    )
    text = f"{done.stdout}\n{done.stderr}"
    match = _VERSION_RE.search(text)
    if match:
        build = match.group("build") or match.group("old_build")
        commit = match.group("commit") or match.group("old_commit")
        return f"{build} ({commit})"
    return next((line for line in text.splitlines() if line.strip()), "unknown")


def expand_binary(binary: str) -> str:
    """Expand a leading ``~`` of a binary path; a bare name is left for ``PATH``.

    Parameters
    ----------
    binary : str
        Executable name (looked up on ``PATH``) or path.

    Returns
    -------
    str
        The name, or the path with ``~`` expanded.
    """
    return str(Path(binary).expanduser()) if binary.startswith("~") else binary


class LlamaServer:
    """One ``llama-server`` subprocess serving a pinned GGUF file.

    Parameters
    ----------
    model_file : Path or str
        GGUF file (``~`` is expanded).
    sha256 : str or None
        Expected sha256 of the file; checked before starting when given.
    flags : Sequence[str]
        Extra command-line flags (context size, parallel slots, embedding
        mode, ...). ``--host``, ``--port`` and ``--model`` are added here.
    binary : str, default "llama-server"
        Executable name on ``PATH`` or path (``~`` is expanded).
    extra_files : Sequence[tuple[Path or str, str or None]]
        Other files of a multi-file GGUF and their expected sha256 (``None``:
        not checked), verified like ``model_file`` before starting.
        llama.cpp loads them itself from ``model_file``'s directory by
        their split names; they are listed here only to be verified and
        recorded.
    hf_repo, hf_revision : str or None
        Where the file comes from (provenance only).
    startup_timeout_s : float
        Seconds to wait for ``/health`` to return 200.
    popen : Callable
        Process factory (injectable for tests).
    http : httpx.Client or None
        Client used for health checks (injectable for tests).
    sleep : Callable[[float], None]
        Sleep function (injectable for tests).
    """

    def __init__(
        self,
        model_file: Path | str,
        *,
        sha256: str | None = None,
        flags: Sequence[str] = (),
        binary: str = DEFAULT_BINARY,
        extra_files: Sequence[tuple[Path | str, str | None]] = (),
        hf_repo: str | None = None,
        hf_revision: str | None = None,
        startup_timeout_s: float = STARTUP_TIMEOUT_S,
        popen: Callable[..., "subprocess.Popen[bytes]"] = subprocess.Popen,
        http: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Store the settings; nothing is started until :meth:`start`."""
        self.model_file = Path(model_file).expanduser()
        self.sha256 = sha256
        self.flags = list(flags)
        self.binary = expand_binary(binary)
        self.extra_files = [(Path(p).expanduser(), s) for p, s in extra_files]
        self.extra_digests: list[str] = []
        self.hf_repo = hf_repo
        self.hf_revision = hf_revision
        self.startup_timeout_s = startup_timeout_s
        self._popen = popen
        self._http = http or httpx.Client(timeout=5.0, trust_env=False)
        self._sleep = sleep
        self.process: subprocess.Popen[bytes] | None = None
        self.port: int | None = None
        self.version = ""
        self.digest = ""
        self.resolved_binary = ""
        self.load_s: float | None = None
        self._log: IO[bytes] | None = None

    @property
    def url(self) -> str:
        """Base URL of the running server.

        Raises
        ------
        LlamaServerError
            The server is not running.
        """
        if self.port is None:
            raise LlamaServerError("llama-server is not running")
        return f"http://{HOST}:{self.port}"

    def command(self, port: int) -> list[str]:
        """Full argv of the server.

        Parameters
        ----------
        port : int
            Port to listen on.

        Returns
        -------
        list[str]
            Binary, model, host, port and the configured flags.
        """
        return [
            self.resolved_binary or self.binary,
            "--model",
            str(self.model_file),
            "--host",
            HOST,
            "--port",
            str(port),
            *self.flags,
        ]

    def _verify(self) -> None:
        """Resolve the binary and check the model file(s) and their digests."""
        resolved = shutil.which(self.binary)
        if resolved is None:
            raise LlamaServerError(
                f"{self.binary!r} not found; install llama.cpp (brew install llama.cpp)"
            )
        self.resolved_binary = resolved
        self.digest = _check_file(self.model_file, self.sha256)
        self.extra_digests = [_check_file(p, s) for p, s in self.extra_files]
        self.version = server_version(resolved)

    def _log_tail(self, n: int = 20) -> str:
        """Last lines of the server log (for error messages)."""
        if self._log is None:
            return ""
        self._log.flush()
        lines = Path(self._log.name).read_text(errors="replace").splitlines()
        return "\n".join(lines[-n:])

    def start(self) -> "LlamaServer":
        """Verify the model, start the server and wait until it is healthy.

        Returns
        -------
        LlamaServer
            ``self``.

        Raises
        ------
        LlamaServerError
            Binary or model missing, digest mismatch, the process exited or
            ``/health`` did not return 200 in time.
        """
        if self.process is not None:
            return self
        self._verify()
        port = available_port()
        self._log = tempfile.NamedTemporaryFile(  # noqa: SIM115
            prefix="llama-server-", suffix=".log", delete=False
        )
        argv = self.command(port)
        logger.info("starting %s", " ".join(argv))
        start = time.perf_counter()
        self.process = self._popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.port = port
        try:
            self._wait_healthy()
        except BaseException:
            self.close()
            raise
        self.load_s = round(time.perf_counter() - start, 2)
        logger.info("llama-server ready on port %d in %.1f s", port, self.load_s)
        return self

    def _wait_healthy(self) -> None:
        """Poll ``/health`` until 200, the process exits or time runs out."""
        assert self.process is not None
        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            code = self.process.poll()
            if code is not None:
                raise LlamaServerError(
                    f"llama-server exited with code {code}:\n{self._log_tail()}"
                )
            try:
                if self._http.get(f"{self.url}/health").status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            self._sleep(HEALTH_POLL_S)
        raise LlamaServerError(
            f"llama-server not ready after {self.startup_timeout_s:.0f} s:\n"
            f"{self._log_tail()}"
        )

    def info(self) -> dict[str, Any]:
        """Provenance of the server (stable across restarts).

        Returns
        -------
        dict
            Backend, binary, build, model file, sha256, extra files of a
            multi-file GGUF with their sha256, Hugging Face repo and
            revision, flags and load seconds.
        """
        return {
            "backend": "llama-server",
            "binary": self.resolved_binary or self.binary,
            "version": self.version,
            "model_file": str(self.model_file),
            "sha256": self.digest or self.sha256,
            "extra_files": [
                {"file": str(path), "sha256": actual or expected}
                for (path, expected), actual in zip(
                    self.extra_files,
                    self.extra_digests or [""] * len(self.extra_files),
                    strict=True,
                )
            ],
            "hf_repo": self.hf_repo,
            "hf_revision": self.hf_revision,
            "flags": list(self.flags),
            "load_s": self.load_s,
        }

    def close(self) -> None:
        """Stop the server (SIGTERM, then SIGKILL) and remove its log."""
        process, self.process, self.port = self.process, None, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                logger.warning("llama-server did not stop; killing it")
                process.kill()
                process.wait(timeout=STOP_TIMEOUT_S)
        if self._log is not None:
            self._log.close()
            Path(self._log.name).unlink(missing_ok=True)
            self._log = None

    def __enter__(self) -> "LlamaServer":
        """Start the server."""
        return self.start()

    def __exit__(self, *exc: object) -> None:
        """Stop the server."""
        self.close()


class ExtraFile(BaseModel):
    """Another file of a multi-file GGUF (``extra_files`` of a server block).

    Attributes
    ----------
    file : str
        Path (``~`` allowed); llama.cpp expects it next to ``model_file``
        under its split name.
    sha256 : str or None
        Pinned sha256, checked before every start.
    """

    model_config = ConfigDict(extra="forbid")

    file: str
    sha256: str | None = None


class ServerConfig(BaseModel):
    """``server`` block of a llama-server model in ``configs/models.yaml``.

    Attributes
    ----------
    model_file : str
        GGUF path (``~`` allowed); kept outside the repository. For a
        multi-file GGUF, the first file.
    sha256 : str or None
        Pinned sha256 of the file, checked before every start.
    extra_files : list[ExtraFile]
        The other files of a multi-file GGUF, each with its pinned sha256.
    hf_repo, hf_revision : str or None
        Hugging Face repository and commit the file was downloaded from.
    binary : str
        ``llama-server`` executable: a name on ``PATH`` or a path (``~``
        allowed), so a model can pin its own build.
    flags : list[str]
        Command-line flags besides model, host and port.
    startup_timeout_s : float
        Seconds to wait for ``/health``.
    """

    model_config = ConfigDict(extra="forbid")

    model_file: str
    sha256: str | None = None
    extra_files: list[ExtraFile] = Field(default_factory=list)
    hf_repo: str | None = None
    hf_revision: str | None = None
    binary: str = DEFAULT_BINARY
    flags: list[str] = Field(default_factory=list)
    startup_timeout_s: float = STARTUP_TIMEOUT_S

    def build(self) -> LlamaServer:
        """Return an (unstarted) :class:`LlamaServer` with these settings.

        Returns
        -------
        LlamaServer
            Server to :meth:`LlamaServer.start`.
        """
        return LlamaServer(
            self.model_file,
            sha256=self.sha256,
            flags=self.flags,
            binary=self.binary,
            extra_files=[(f.file, f.sha256) for f in self.extra_files],
            hf_repo=self.hf_repo,
            hf_revision=self.hf_revision,
            startup_timeout_s=self.startup_timeout_s,
        )
