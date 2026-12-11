"""Hybrid RAG index: BM25 + dense embeddings fused by reciprocal rank fusion.

Layout of the index directory (``data/rag/`` by default)::

    cards.parquet, cards.json    corpus (tbench build-cards)
    bm25_vocab.txt, bm25.npz     BM25 postings
    embeddings.npy               float16 unit vectors, one row per card
    index.json                   metadata: corpus digest, embedder name and
                                 digest, BM25 and fusion settings, build
                                 times and file sizes
    emb_parts/                   partial embeddings while a build runs

``build_index`` embeds the corpus in parts of ``part_size`` cards, sending
``batch_size`` cards per request, one request at a time; finished parts are
kept, so an interrupted build resumes where it stopped (parts are discarded
when the corpus or the embedder changes). :class:`HybridRetriever` answers
one query with the top ``candidates`` of each retriever fused by RRF
(``k = 60``) and keeps the first ``top_k = 10`` cards (PROTOCOL.md section 3).
"""

import json
import math
import shutil
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

from targetbench.logging import get_logger
from targetbench.provenance import git_state
from targetbench.rag.bm25 import BM25, POSTINGS_NAME, VOCAB_NAME, top_n
from targetbench.rag.cards import (
    CARDS_META_NAME,
    CARDS_NAME,
    cards_digest,
    read_cards,
)
from targetbench.rag.embed import (
    Embedder,
    EmbedderConfig,
    LlamaServerEmbedder,
    embed_documents,
    embed_query,
)

logger = get_logger(__name__)

INDEX_META_NAME = "index.json"
EMBEDDINGS_NAME = "embeddings.npy"
PARTS_DIR = "emb_parts"
STATE_NAME = "state.json"
RRF_K = 60
TOP_K = 10
CANDIDATES = 100
PART_SIZE = 2048
BATCH_SIZE = 32
_DENSE_CHUNK = 32768


class RetrievedCard(BaseModel):
    """One card returned for a query.

    Attributes
    ----------
    card_id : str
        Card id.
    kind : str
        Card kind.
    rank : int
        1-based rank after fusion.
    score : float
        RRF score.
    bm25_rank, dense_rank : int or None
        1-based rank in each retriever's candidates (``None``: not a
        candidate).
    """

    card_id: str
    kind: str
    rank: int
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


def rrf(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion.

    Parameters
    ----------
    rankings : Sequence[Sequence[int]]
        Document indices of each retriever, best first.
    k : int, default 60
        RRF constant.

    Returns
    -------
    list[tuple[int, float]]
        ``(index, sum of 1 / (k + rank))``, best first, ties by index.
    """
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            scores[index] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """Write JSON atomically (temporary file, then rename)."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object, or ``{}`` when the file does not exist."""
    if not path.exists():
        return {}
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def _embed_corpus(
    texts: Sequence[str],
    directory: Path,
    embedder: Embedder,
    identity: dict[str, Any],
    batch_size: int,
    part_size: int,
    pause_s: float,
    sleep: Callable[[float], None],
) -> tuple[float, int, int]:
    """Embed every text (resumable); return seconds, dimension, parts reused."""
    parts = directory / PARTS_DIR
    state_path = parts / STATE_NAME
    state = _read_json(state_path)
    if parts.exists() and {k: state.get(k) for k in identity} != identity:
        logger.info("corpus or embedder changed: discarding %s", parts)
        shutil.rmtree(parts)
        state = {}
    parts.mkdir(parents=True, exist_ok=True)
    state = {**identity, "embed_s": float(state.get("embed_s", 0.0))}
    _write_json(state_path, state)
    n_parts = math.ceil(len(texts) / part_size)
    reused = 0
    for p in range(n_parts):
        path = parts / f"part-{p:05d}.npy"
        if path.exists():
            reused += 1
            continue
        start = time.perf_counter()
        chunk = texts[p * part_size : (p + 1) * part_size]
        vectors = []
        for i in range(0, len(chunk), batch_size):
            vectors.append(embed_documents(embedder, chunk[i : i + batch_size]))
            if pause_s:
                sleep(pause_s)
        tmp = parts / f"part-{p:05d}.tmp.npy"
        np.save(tmp, np.concatenate(vectors).astype(np.float16))
        tmp.replace(path)
        state["embed_s"] += time.perf_counter() - start
        _write_json(state_path, state)
        logger.info(
            "embedded part %d/%d (%.0f s so far)", p + 1, n_parts, state["embed_s"]
        )
    matrix = np.concatenate(
        [np.load(parts / f"part-{p:05d}.npy") for p in range(n_parts)]
    )
    if matrix.shape[0] != len(texts):
        raise ValueError(f"{matrix.shape[0]} embeddings for {len(texts)} cards")
    tmp = directory / f"{EMBEDDINGS_NAME}.tmp.npy"
    np.save(tmp, matrix)
    tmp.replace(directory / EMBEDDINGS_NAME)
    shutil.rmtree(parts)
    return float(state["embed_s"]), int(matrix.shape[1]), reused


def _embedder_config(embedder: Embedder) -> dict[str, Any] | None:
    """Settings that rebuild the query embedder of an index, if known."""
    config = getattr(embedder, "config", None)
    return (
        config.model_dump(mode="json") if isinstance(config, EmbedderConfig) else None
    )


def default_embedder(built: dict[str, Any]) -> Embedder:
    """Query embedder of an index, rebuilt from its ``index.json`` record.

    Parameters
    ----------
    built : dict
        ``embedder`` block of ``index.json``.

    Returns
    -------
    Embedder
        A started :class:`LlamaServerEmbedder` with the recorded settings.

    Raises
    ------
    ValueError
        The index records no llama-server embedder settings (e.g. an index
        built with Ollama before amendment A4).
    """
    if not built.get("config"):
        raise ValueError(
            f"index embedder {built.get('model')!r} ({built.get('provider')}) "
            "cannot be started from index.json; rebuild the index"
        )
    return LlamaServerEmbedder(EmbedderConfig.model_validate(built["config"]))


def build_index(
    directory: Path,
    embedder: Embedder,
    *,
    batch_size: int = BATCH_SIZE,
    part_size: int = PART_SIZE,
    pause_s: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Build (or resume) the BM25 and dense index of ``directory/cards.parquet``.

    Parameters
    ----------
    directory : Path
        Directory holding ``cards.parquet``; the index is written next to it.
    embedder : Embedder
        Document embedder (its model must be installed).
    batch_size : int, default 32
        Cards per embedding request.
    part_size : int, default 2048
        Cards per resumable part.
    pause_s : float, default 0
        Pause after each request (keeps a laptop cool on long builds).
    sleep : Callable[[float], None]
        Sleep function (injectable for tests).

    Returns
    -------
    dict
        The metadata written to ``index.json``.

    Raises
    ------
    ValueError
        The embedder's model is not available.
    """
    table = read_cards(directory / CARDS_NAME)
    card_ids = table.column("card_id").to_pylist()
    texts = table.column("text").to_pylist()
    digest = cards_digest(card_ids, texts)
    info = embedder.info()
    if not info.get("digest"):
        raise ValueError(
            f"embedding model {embedder.model!r} is not available; download its "
            "GGUF file (see README, Quickstart)"
        )
    start = time.perf_counter()
    bm25 = BM25.build(texts)
    bm25.save(directory)
    bm25_s = time.perf_counter() - start
    logger.info("BM25: %s in %.1f s", bm25.stats(), bm25_s)
    previous = _read_json(directory / INDEX_META_NAME)
    identity = {
        "cards_sha256": digest,
        "model": embedder.model,
        "digest": info["digest"],
        "doc_prefix": embedder.doc_prefix,
    }
    old = previous.get("embedder", {})
    if (
        (directory / EMBEDDINGS_NAME).exists()
        and previous.get("cards_sha256") == digest
        and {k: old.get(k) for k in ("model", "digest", "doc_prefix")}
        == {k: identity[k] for k in ("model", "digest", "doc_prefix")}
    ):
        logger.info("embeddings up to date: reusing %s", EMBEDDINGS_NAME)
        embed_s, dim, reused = float(previous["build_s"]["embeddings"]), old["dim"], -1
    else:
        embed_s, dim, reused = _embed_corpus(
            texts,
            directory,
            embedder,
            {**identity, "part_size": part_size},
            batch_size,
            part_size,
            pause_s,
            sleep,
        )
    commit, dirty = git_state()
    cards_meta = _read_json(directory / CARDS_META_NAME)
    sizes = {
        name: (directory / name).stat().st_size
        for name in (CARDS_NAME, VOCAB_NAME, POSTINGS_NAME, EMBEDDINGS_NAME)
    }
    meta: dict[str, Any] = {
        "cards_sha256": digest,
        "n_cards": len(card_ids),
        "release": table.column("release")[0].as_py() if len(card_ids) else None,
        "counts": cards_meta.get("counts"),
        "rule": cards_meta.get("rule"),
        "bm25": bm25.stats(),
        "embedder": {
            "provider": getattr(embedder, "provider", "custom"),
            "model": embedder.model,
            "digest": info["digest"],
            "details": info.get("details"),
            "dim": dim,
            "query_prefix": embedder.query_prefix,
            "doc_prefix": embedder.doc_prefix,
            "dtype": "float16",
            "batch_size": batch_size,
            "config": _embedder_config(embedder),
        },
        "fusion": {
            "method": "rrf",
            "k": RRF_K,
            "candidates": CANDIDATES,
            "top_k": TOP_K,
        },
        "build_s": {"bm25": round(bm25_s, 1), "embeddings": round(embed_s, 1)},
        "parts_reused": reused,
        "sizes_bytes": sizes,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
    }
    _write_json(directory / INDEX_META_NAME, meta)
    return meta


class HybridRetriever:
    """BM25 + dense retrieval over a built index, fused by RRF.

    Parameters
    ----------
    directory : Path
        Index directory (see the module docstring).
    embedder : Embedder or None
        Query embedder; default the llama-server embedder the index was
        built with (:func:`default_embedder`, closed by :meth:`close`).
    top_k : int, default 10
        Cards returned.
    candidates : int, default 100
        Candidates taken from each retriever before fusion.
    rrf_k : int, default 60
        RRF constant.

    Raises
    ------
    FileNotFoundError
        The index or the cards are missing.
    ValueError
        The cards changed since the index was built, or the embedder's
        digest differs from the one the index was built with.
    """

    def __init__(
        self,
        directory: Path,
        embedder: Embedder | None = None,
        *,
        top_k: int = TOP_K,
        candidates: int = CANDIDATES,
        rrf_k: int = RRF_K,
    ) -> None:
        meta_path = directory / INDEX_META_NAME
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} not found; run `tbench build-index`")
        self.directory = directory
        self.meta = _read_json(meta_path)
        table = read_cards(directory / CARDS_NAME)
        self.card_ids: list[str] = table.column("card_id").to_pylist()
        self.kinds: list[str] = table.column("kind").to_pylist()
        self.entity_ids: list[list[str]] = table.column("entity_ids").to_pylist()
        self.texts: list[str] = table.column("text").to_pylist()
        if cards_digest(self.card_ids, self.texts) != self.meta["cards_sha256"]:
            raise ValueError(
                f"{directory / CARDS_NAME} changed since the index was built; "
                "run `tbench build-index`"
            )
        self.position = {c: i for i, c in enumerate(self.card_ids)}
        self.bm25 = BM25.load(directory)
        self.embeddings = np.load(directory / EMBEDDINGS_NAME, mmap_mode="r")
        built = self.meta["embedder"]
        self._own_embedder = embedder is None
        self.embedder: Embedder = embedder or default_embedder(built)
        live = self.embedder.info().get("digest")
        if live != built["digest"]:
            if self._own_embedder:
                self.embedder.close()
            raise ValueError(
                f"embedder {self.embedder.model!r} digest {live!r} differs from the "
                f"index ({built['digest']!r}); rebuild the index"
            )
        self.top_k = top_k
        self.candidates = candidates
        self.rrf_k = rrf_k

    def dense_scores(self, vector: np.ndarray) -> np.ndarray:
        """Cosine similarity of every card to a unit query vector.

        Parameters
        ----------
        vector : numpy.ndarray
            Query embedding (d,).

        Returns
        -------
        numpy.ndarray
            One float32 similarity per card.
        """
        query = np.asarray(vector, dtype=np.float32)
        out = np.empty(len(self.card_ids), dtype=np.float32)
        for start in range(0, len(out), _DENSE_CHUNK):
            block = np.asarray(
                self.embeddings[start : start + _DENSE_CHUNK], dtype=np.float32
            )
            out[start : start + len(block)] = block @ query
        return out

    def search(self, query: str) -> list[RetrievedCard]:
        """Retrieve the top cards for a query.

        Parameters
        ----------
        query : str
            Query text (the question prompt).

        Returns
        -------
        list[RetrievedCard]
            Up to ``top_k`` cards, best first.
        """
        lexical = [i for i, _ in self.bm25.top(query, self.candidates)]
        dense = [
            i
            for i, _ in top_n(
                self.dense_scores(embed_query(self.embedder, query)), self.candidates
            )
        ]
        bm25_rank = {i: r for r, i in enumerate(lexical, start=1)}
        dense_rank = {i: r for r, i in enumerate(dense, start=1)}
        fused = rrf([lexical, dense], self.rrf_k)[: self.top_k]
        return [
            RetrievedCard(
                card_id=self.card_ids[i],
                kind=self.kinds[i],
                rank=rank,
                score=round(score, 6),
                bm25_rank=bm25_rank.get(i),
                dense_rank=dense_rank.get(i),
            )
            for rank, (i, score) in enumerate(fused, start=1)
        ]

    def text(self, card_id: str) -> str:
        """Text of a card.

        Parameters
        ----------
        card_id : str
            Card id.

        Returns
        -------
        str
            Card text.
        """
        return self.texts[self.position[card_id]]

    def card(self, card_id: str) -> tuple[str, list[str], str]:
        """Kind, entity ids and text of a card.

        Parameters
        ----------
        card_id : str
            Card id.

        Returns
        -------
        tuple[str, list[str], str]
            Kind, entity ids and text.
        """
        i = self.position[card_id]
        return self.kinds[i], self.entity_ids[i], self.texts[i]

    def settings(self) -> dict[str, Any]:
        """Retrieval settings recorded in a run's provenance.

        Returns
        -------
        dict
            Corpus digest and size, corpus rule, BM25, embedder (name and
            digest) and fusion settings, and when the index was built.
        """
        return {
            "index_dir": str(self.directory),
            "cards_sha256": self.meta["cards_sha256"],
            "n_cards": self.meta["n_cards"],
            "release": self.meta.get("release"),
            "rule": self.meta.get("rule"),
            "bm25": self.meta.get("bm25"),
            "embedder": self.meta["embedder"],
            "fusion": {
                "method": "rrf",
                "k": self.rrf_k,
                "candidates": self.candidates,
                "top_k": self.top_k,
            },
            "index_built_at": self.meta.get("built_at"),
        }

    def close(self) -> None:
        """Close the query embedder if this retriever created it."""
        if self._own_embedder:
            self.embedder.close()
