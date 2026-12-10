"""Text embedders for the dense half of the RAG index.

:class:`OllamaEmbedder` calls a local Ollama server (``/api/embed``) with
the asymmetric prefixes its model expects (``search_query:`` /
``search_document:`` for ``nomic-embed-text``). Vectors are L2-normalised so
that cosine similarity is a dot product. Retries follow PROTOCOL.md section 8
(transport errors, 429 and 5xx only).
"""

import contextlib
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import httpx
import numpy as np

from targetbench.llm import OLLAMA_URL, RETRY_DELAYS_S, LLMError, _HttpBackend

DEFAULT_EMBED_MODEL = "nomic-embed-text"
# (query prefix, document prefix) per model family.
EMBED_PREFIXES = {
    "nomic-embed-text": ("search_query: ", "search_document: "),
    "mxbai-embed-large": (
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
}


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


class OllamaEmbedder(_HttpBackend):
    """Embedder backed by a local Ollama model.

    Parameters
    ----------
    model : str, default "nomic-embed-text"
        Ollama model tag.
    base_url : str
        Server URL.
    keep_alive : str, default "5m"
        How long Ollama keeps the model loaded between requests.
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
        model: str = DEFAULT_EMBED_MODEL,
        *,
        base_url: str = OLLAMA_URL,
        keep_alive: str = "5m",
        timeout_s: float = 300.0,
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
        self.keep_alive = keep_alive
        family = model.split(":")[0]
        self.query_prefix, self.doc_prefix = EMBED_PREFIXES.get(family, ("", ""))

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embed texts in one request.

        Parameters
        ----------
        texts : Sequence[str]
            Texts (prefixes already applied).

        Returns
        -------
        numpy.ndarray
            Unit vectors (n x d).

        Raises
        ------
        LLMError
            Request failed or returned the wrong number of vectors.
        """
        data, _ = self._post(
            "/api/embed",
            {
                "model": self.model,
                "input": list(texts),
                "truncate": True,
                "keep_alive": self.keep_alive,
            },
        )
        vectors = data.get("embeddings") or []
        if len(vectors) != len(texts):
            raise LLMError(f"expected {len(texts)} embeddings, got {len(vectors)}")
        return normalise(np.array(vectors, dtype=np.float32))

    def info(self) -> dict[str, Any]:
        """Name, digest, size and details of the model from ``/api/tags``.

        Returns
        -------
        dict
            Empty when the model is not installed or the server is down.
        """
        try:
            response = self._http.get("/api/tags")
            response.raise_for_status()
            models = response.json().get("models") or []
        except (httpx.HTTPError, ValueError):
            return {}
        names = {self.model, f"{self.model}:latest"}
        for entry in models:
            if names & {entry.get("name"), entry.get("model")}:
                return {k: entry.get(k) for k in ("name", "digest", "size", "details")}
        return {}

    def close(self) -> None:
        """Unload the model, then close the connection pool."""
        with contextlib.suppress(httpx.HTTPError):
            self._http.post(
                "/api/embed", json={"model": self.model, "input": [], "keep_alive": 0}
            )
        super().close()
