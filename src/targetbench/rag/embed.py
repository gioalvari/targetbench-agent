"""Text embedders for the dense half of the RAG index.

:class:`LlamaServerEmbedder` starts its own llama.cpp ``llama-server`` in
embedding mode (``--embedding --pooling mean``) with a pinned GGUF file and
calls ``/v1/embeddings``. Texts get the asymmetric prefixes the model expects
(``search_query: `` / ``search_document: `` for ``nomic-embed-text``), set in
``configs/models.yaml``. Vectors are L2-normalised client-side so that cosine
similarity is a dot product, whatever the server returns. Retries follow
PROTOCOL.md section 8 (transport errors, 429 and 5xx only).
"""

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import httpx
import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict

from targetbench.llama_server import ManagedServer, ServerConfig
from targetbench.llm import (
    DEFAULT_MODELS_CONFIG,
    RETRY_DELAYS_S,
    LLMError,
    _HttpBackend,
)


class Embedder(Protocol):
    """Anything that turns texts into unit vectors."""

    model: str
    query_prefix: str
    doc_prefix: str

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embed texts as given (prefixes already applied)."""
        ...  # pragma: no cover

    def info(self) -> dict[str, Any]:
        """Model name, digest and details."""
        ...  # pragma: no cover

    def close(self) -> None:
        """Release resources."""
        ...  # pragma: no cover


def normalise(vectors: np.ndarray) -> np.ndarray:
    """L2-normalise rows (zero rows stay zero).

    Parameters
    ----------
    vectors : numpy.ndarray
        Matrix (n x d).

    Returns
    -------
    numpy.ndarray
        float32 matrix with unit rows.
    """
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


def embed_documents(embedder: Embedder, texts: Sequence[str]) -> np.ndarray:
    """Embed corpus documents with the embedder's document prefix.

    Parameters
    ----------
    embedder : Embedder
        Embedder.
    texts : Sequence[str]
        Documents.

    Returns
    -------
    numpy.ndarray
        Unit vectors (n x d).
    """
    return embedder.embed([embedder.doc_prefix + t for t in texts])


def embed_query(embedder: Embedder, text: str) -> np.ndarray:
    """Embed a query with the embedder's query prefix.

    Parameters
    ----------
    embedder : Embedder
        Embedder.
    text : str
        Query.

    Returns
    -------
    numpy.ndarray
        Unit vector (d,).
    """
    vectors: np.ndarray = embedder.embed([embedder.query_prefix + text])
    return vectors[0]


class EmbedderConfig(BaseModel):
    """``embedder`` block of ``configs/models.yaml``.

    Attributes
    ----------
    model : str
        Short model name recorded in the index.
    query_prefix, doc_prefix : str
        Prefixes of queries and documents.
    server : ServerConfig
        Pinned GGUF file and ``llama-server`` flags.
    timeout_s : float
        Per-request timeout.
    """

    model_config = ConfigDict(extra="forbid")

    model: str
    query_prefix: str = ""
    doc_prefix: str = ""
    server: ServerConfig
    timeout_s: float = 300.0


def load_embedder_config(path: Path = DEFAULT_MODELS_CONFIG) -> EmbedderConfig:
    """Read the ``embedder`` block of a models YAML file.

    Parameters
    ----------
    path : Path, optional
        YAML with a top-level ``embedder`` mapping.

    Returns
    -------
    EmbedderConfig
        Embedder settings.

    Raises
    ------
    ValueError
        The file has no ``embedder`` block.
    """
    raw = yaml.safe_load(path.read_text()) or {}
    if "embedder" not in raw:
        raise ValueError(f"{path} has no 'embedder' block")
    return EmbedderConfig.model_validate(raw["embedder"])


class LlamaServerEmbedder(_HttpBackend):
    """Embedder backed by its own ``llama-server`` process.

    Parameters
    ----------
    config : EmbedderConfig
        Model, prefixes and server settings.
    server : ManagedServer or None
        Ready server (tests); default ``config.server.build()``, started
        here and stopped by :meth:`close`.
    transport : httpx.BaseTransport or None
        Injectable transport (tests).
    retry_delays_s : Sequence[float]
        Backoff before each retry.
    sleep : Callable[[float], None]
        Sleep function (injectable for tests).
    """

    provider = "llama_server"

    def __init__(
        self,
        config: EmbedderConfig,
        *,
        server: ManagedServer | None = None,
        transport: httpx.BaseTransport | None = None,
        retry_delays_s: Sequence[float] = RETRY_DELAYS_S,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Start the server and connect to it (no proxy for localhost)."""
        self.config = config
        self.model = config.model
        self.query_prefix = config.query_prefix
        self.doc_prefix = config.doc_prefix
        self.server = (server or config.server.build()).start()
        http = httpx.Client(
            base_url=self.server.url,
            timeout=config.timeout_s,
            trust_env=False,
            transport=transport,
        )
        super().__init__(http, retry_delays_s, sleep)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embed texts in one request.

        Parameters
        ----------
        texts : Sequence[str]
            Texts (prefixes already applied).

        Returns
        -------
        numpy.ndarray
            Unit vectors (n x d), in input order.

        Raises
        ------
        LLMError
            Request failed or returned the wrong number of vectors.
        """
        data, _ = self._post(
            "/v1/embeddings",
            {"model": self.model, "input": list(texts), "encoding_format": "float"},
        )
        rows = sorted(data.get("data") or [], key=lambda d: int(d.get("index", 0)))
        if len(rows) != len(texts):
            raise LLMError(f"expected {len(texts)} embeddings, got {len(rows)}")
        return normalise(np.array([r["embedding"] for r in rows], dtype=np.float32))

    def info(self) -> dict[str, Any]:
        """Digest (GGUF sha256) and server provenance.

        Returns
        -------
        dict
            ``name``, ``digest`` and ``details`` (build, file, repo,
            revision, flags).
        """
        details = self.server.info()
        return {"name": self.model, "digest": details.get("sha256"), "details": details}

    def close(self) -> None:
        """Close the connection pool and stop the server."""
        super().close()
        self.server.close()
