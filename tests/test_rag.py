"""Tests for the RAG cards, BM25, embedder, index and retriever (no network)."""

import json
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

from targetbench import cli
from targetbench.llm import LLMError
from targetbench.rag import cards as rc
from targetbench.rag import index as ri
from targetbench.rag.bm25 import BM25, tokenize, top_n
from targetbench.rag.embed import (
    EmbedderConfig,
    LlamaServerEmbedder,
    embed_documents,
    embed_query,
    load_embedder_config,
    normalise,
)
from targetbench.store import Store
from tests import synthetic

ROOT = Path(__file__).resolve().parents[1]
DIM = 32


class HashEmbedder:
    """Deterministic bag-of-words embedder (feature hashing), no network."""

    def __init__(
        self,
        model: str = "mock-embed",
        digest: str = "sha256:mock",
        fail_after: int | None = None,
    ) -> None:
        self.model = model
        self.digest = digest
        self.fail_after = fail_after
        self.query_prefix = "query: "
        self.doc_prefix = "doc: "
        self.calls = 0
        self.closed = False

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise LLMError("embedding server went away", retries=5)
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in tokenize(text):
                out[i, zlib.crc32(token.encode()) % DIM] += 1.0
        return normalise(out)

    def info(self) -> dict[str, Any]:
        return {"digest": self.digest, "details": {"family": "mock"}}

    def close(self) -> None:
        self.closed = True


@pytest.fixture(scope="module")
def cards(store: Store) -> list[rc.Card]:
    return rc.build_cards(store)


@pytest.fixture(scope="module")
def rag_dir(cards: list[rc.Card], tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("rag")
    rc.write_cards(cards, directory / rc.CARDS_NAME)
    ri.build_index(directory, HashEmbedder(), part_size=16, batch_size=4)
    return directory


def _by_id(cards: list[rc.Card]) -> dict[str, rc.Card]:
    return {c["card_id"]: c for c in cards}


# ---------------------------------------------------------------- cards


def test_cards_cover_kinds_and_are_deterministic(
    store: Store, cards: list[rc.Card]
) -> None:
    kinds = {c["kind"] for c in cards}
    assert kinds == set(rc.CARD_KINDS) - {"perturbation_effects"}
    assert [c["kind"] for c in cards] == sorted(
        (c["kind"] for c in cards), key=rc.CARD_KINDS.index
    )
    assert all(c["release"] == synthetic.RELEASE for c in cards)
    assert all(len(c["text"]) <= rc.MAX_CARD_CHARS for c in cards)
    assert all(c["entity_ids"] and c["text"] for c in cards)
    assert rc.build_cards(store) == cards


def test_card_contents(cards: list[rc.Card]) -> None:
    by_id = _by_id(cards)
    tail1 = by_id[f"target:{synthetic.TAIL[0]}"]["text"]
    assert "TAIL1" in tail1 and "blood -0.8 (n=5)" in tail1
    assert "skin" not in tail1  # 2 lines, below the minimum
    gene1 = by_id[f"target:{synthetic.gene_id(1)}"]["text"]
    assert "small molecule yes" in gene1 and "core essential yes" in gene1
    assert "2 known drugs" in gene1
    unscreened = by_id[f"target:{synthetic.TAIL[5]}"]["text"]
    assert "not screened" in unscreened
    lines_free = by_id[f"target:{synthetic.gene_id(2)}"]["text"]
    assert "Most negative tissue means" not in lines_free  # 1 line in blood

    d1 = synthetic.disease_id(1)
    disease = by_id[f"disease:{d1}"]
    assert "Description: Synthetic disease 1." in disease["text"]
    assert "FAMOUS 0.95" in disease["text"]
    assert disease["entity_ids"][0] == d1 and len(disease["entity_ids"]) == 6
    genetic = by_id[f"disease_genetic:{d1}"]["text"]
    assert "1. GENE1 0.833" in genetic and "(12 targets with" in genetic
    assoc = by_id[f"association:{d1}:1"]
    assert "ranked 1-5 of 14" in assoc["text"]
    assert (
        "- GENE1: overall 0.833 (rank 2); genetic_association 0.833" in (assoc["text"])
    )
    assert f"association:{d1}:3" in by_id and f"association:{d1}:4" not in by_id

    gwas = by_id[f"gwas:{synthetic.TAIL_DISEASES[0]}:1"]
    assert "GCST0003 'Tail trait' (PMID 333): 6 credible sets" in gwas["text"]
    assert "p=1e-20; top L2G genes: TAIL1 0.95, GENE7 0.3" in gwas["text"]
    assert synthetic.TAIL[0] in gwas["entity_ids"]
    d1_gwas = by_id[f"gwas:{d1}:1"]["text"]
    assert d1_gwas.index("GCST0001") < d1_gwas.index("GCST0002")
    l2g = by_id[f"disease_l2g:{d1}"]["text"]
    assert "1. GENE3 (2 studies, 3 credible sets, max L2G 0.9)" in l2g

    pert = next(
        c
        for c in cards
        if c["kind"] == "perturbation"
        and c["card_id"].startswith("perturbation:K562:1_")
    )
    assert "knockdown of GENE1" in pert["text"] and "GENE2 0.9" in pert["text"]
    assert synthetic.gene_id(2) in pert["entity_ids"]


def test_card_chunks_and_effects_card(store: Store) -> None:
    rule = rc.CorpusRule(assoc_top_n=3, assoc_chunk=2, gwas_chunk=1, effects_first=3)
    built = _by_id(rc.build_cards(store, rule))
    d1 = synthetic.disease_id(1)
    assert "ranked 3-3 of 14" in built[f"association:{d1}:2"]["text"]
    assert f"association:{d1}:3" not in built
    assert f"gwas:{d1}:2" in built
    effects = [c for c in built.values() if c["kind"] == "perturbation_effects"]
    assert effects and "readout genes ranked 4-" in effects[0]["text"]


def test_write_and_read_cards(cards: list[rc.Card], tmp_path: Path) -> None:
    out = tmp_path / "rag" / rc.CARDS_NAME
    meta = rc.write_cards(cards, out)
    assert meta["n_cards"] == len(cards) == sum(meta["counts"].values())
    assert meta["release"] == synthetic.RELEASE and meta["over_max_chars"] == 0
    assert json.loads((out.parent / rc.CARDS_META_NAME).read_text()) == meta
    table = rc.read_cards(out)
    assert table.column("card_id").to_pylist() == [c["card_id"] for c in cards]
    assert table.column("entity_ids").to_pylist()[0] == cards[0]["entity_ids"]
    assert meta["cards_sha256"] == rc.cards_digest(
        [c["card_id"] for c in cards], [c["text"] for c in cards]
    )
    with pytest.raises(FileNotFoundError, match="build-cards"):
        rc.read_cards(tmp_path / "missing.parquet")
    assert rc.write_cards([], tmp_path / "empty" / rc.CARDS_NAME)["chars"] == {}


# ---------------------------------------------------------------- BM25


def test_tokenize() -> None:
    assert tokenize(
        "The MT-CO2 score of MONDO_0005148 is 0.4123 (ENSG00000169174)"
    ) == [
        "mt",
        "co2",
        "score",
        "mondo_0005148",
        "ensg00000169174",
    ]


def test_bm25_ranking_and_roundtrip(tmp_path: Path) -> None:
    texts = [
        "PCSK9 lowers LDL cholesterol",
        "TP53 tumour suppressor in cancer",
        "cancer cancer cancer and more cancer",
        "",
    ]
    index = BM25.build(texts)
    assert index.top("PCSK9 cholesterol", 5)[0][0] == 0
    assert [i for i, _ in index.top("cancer", 5)] == [2, 1]
    assert index.top("unknownword", 5) == []
    index.save(tmp_path)
    loaded = BM25.load(tmp_path)
    np.testing.assert_allclose(loaded.scores("cancer"), index.scores("cancer"))
    assert loaded.stats() == index.stats() and loaded.stats()["n_postings"] == 10
    assert BM25.build([]).stats()["mean_doc_len"] == 0.0


def test_top_n_ties_and_edges() -> None:
    scores = np.array([0.5, 1.0, 0.5, 0.0, 0.5], dtype=np.float32)
    assert top_n(scores, 2) == [(1, 1.0), (0, 0.5)]
    assert [i for i, _ in top_n(scores, 10, positive_only=True)] == [1, 0, 2, 4]
    assert top_n(scores, 0) == [] and top_n(np.array([]), 3) == []


def test_rrf() -> None:
    fused = ri.rrf([[3, 1, 2], [1, 4]], k=60)
    assert [i for i, _ in fused] == [1, 3, 4, 2]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


# ---------------------------------------------------------------- embedder


class FakeServer:
    """Managed-server stand-in."""

    def __init__(self) -> None:
        self.closed = False

    @property
    def url(self) -> str:
        return "http://127.0.0.1:5556"

    def start(self) -> "FakeServer":
        return self

    def info(self) -> dict[str, Any]:
        return {"backend": "llama-server", "sha256": "abc", "version": "9860"}

    def close(self) -> None:
        self.closed = True


EMBED_CONFIG = EmbedderConfig(
    model="nomic-embed-text-v1.5.f16",
    query_prefix="search_query: ",
    doc_prefix="search_document: ",
    server={"model_file": "~/models/x.gguf", "flags": ["--embedding"]},
)


def _llama(handler: Any, server: FakeServer | None = None) -> LlamaServerEmbedder:
    return LlamaServerEmbedder(
        EMBED_CONFIG,
        server=server or FakeServer(),
        transport=httpx.MockTransport(handler),
        retry_delays_s=(0.0, 0.0),
        sleep=lambda s: None,
    )


def test_llama_server_embedder() -> None:
    seen: list[dict[str, Any]] = []
    failures = iter([True, False])

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/embeddings"
        body = json.loads(request.content)
        seen.append(body)
        if next(failures, False):
            return httpx.Response(503, text="busy")
        # Out of order on purpose: rows are sorted by index.
        data = [
            {"index": i, "embedding": [3.0, 4.0] if i == 0 else [0.0, 2.0]}
            for i in range(len(body["input"]))
        ]
        return httpx.Response(200, json={"data": data[::-1]})

    server = FakeServer()
    embedder = _llama(handler, server)
    assert embedder.query_prefix == "search_query: "
    vectors = embed_documents(embedder, ["a", "b"])
    np.testing.assert_allclose(vectors, [[0.6, 0.8], [0.0, 1.0]])
    assert seen[-1]["input"] == ["search_document: a", "search_document: b"]
    assert seen[-1]["encoding_format"] == "float"
    np.testing.assert_allclose(embed_query(embedder, "q"), [0.6, 0.8])
    assert seen[-1]["input"] == ["search_query: q"]
    info = embedder.info()
    assert info["digest"] == "abc" and info["details"]["version"] == "9860"
    embedder.close()
    assert server.closed


def test_llama_server_embedder_errors(tmp_path: Path) -> None:
    def short(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": []})

    with pytest.raises(LLMError, match="expected 1 embeddings"):
        _llama(short).embed(["x"])
    assert normalise(np.zeros((1, 2))).tolist() == [[0.0, 0.0]]
    config = load_embedder_config(ROOT / "configs" / "models.yaml")
    assert config.doc_prefix == "search_document: " and config.server.sha256
    assert "--embedding" in config.server.flags
    empty = tmp_path / "models.yaml"
    empty.write_text("models: []\n")
    with pytest.raises(ValueError, match="no 'embedder'"):
        load_embedder_config(empty)


# ---------------------------------------------------------------- index


def test_build_index_resumes(cards: list[rc.Card], tmp_path: Path) -> None:
    rc.write_cards(cards, tmp_path / rc.CARDS_NAME)
    n_parts = -(-len(cards) // 16)
    with pytest.raises(LLMError):
        ri.build_index(tmp_path, HashEmbedder(fail_after=9), part_size=16, batch_size=4)
    parts = tmp_path / ri.PARTS_DIR
    assert len(list(parts.glob("part-*.npy"))) == 2  # 4 requests per part
    pauses: list[float] = []
    embedder = HashEmbedder()
    meta = ri.build_index(
        tmp_path,
        embedder,
        part_size=16,
        batch_size=4,
        pause_s=0.5,
        sleep=pauses.append,
    )
    assert meta["parts_reused"] == 2 and not parts.exists()
    assert (
        embedder.calls
        == len(pauses)
        == sum(-(-min(16, len(cards) - 16 * p) // 4) for p in range(2, n_parts))
    )
    matrix = np.load(tmp_path / ri.EMBEDDINGS_NAME)
    assert matrix.shape == (len(cards), DIM) and matrix.dtype == np.float16
    assert (
        meta["embedder"]["digest"] == "sha256:mock" and meta["embedder"]["dim"] == DIM
    )
    assert meta["embedder"]["provider"] == "custom"
    assert meta["counts"]["target"] > 0 and meta["sizes_bytes"][ri.EMBEDDINGS_NAME] > 0
    assert json.loads((tmp_path / ri.INDEX_META_NAME).read_text()) == meta

    # Up to date: no embedding request at all.
    again = HashEmbedder()
    meta = ri.build_index(tmp_path, again, part_size=16)
    assert again.calls == 0 and meta["parts_reused"] == -1

    # A different embedder discards stale parts.
    with pytest.raises(LLMError):
        ri.build_index(tmp_path, HashEmbedder(digest="d2", fail_after=4), part_size=16)
    fresh = HashEmbedder(digest="d3")
    meta = ri.build_index(tmp_path, fresh, part_size=16)
    assert meta["parts_reused"] == 0 and meta["embedder"]["digest"] == "d3"


def test_build_index_needs_model(cards: list[rc.Card], tmp_path: Path) -> None:
    rc.write_cards(cards, tmp_path / rc.CARDS_NAME)
    missing = HashEmbedder(digest="")
    with pytest.raises(ValueError, match="download its GGUF"):
        ri.build_index(tmp_path, missing)


def test_retriever(rag_dir: Path) -> None:
    embedder = HashEmbedder()
    retriever = ri.HybridRetriever(rag_dir, embedder)
    hits = retriever.search(
        "Which gene has the highest L2G score at the most significant credible set "
        "of GWAS study GCST0003 ('Tail trait') mapped to 'tail disease A'?"
    )
    assert len(hits) == ri.TOP_K and [h.rank for h in hits] == list(range(1, 11))
    assert hits[0].card_id == f"gwas:{synthetic.TAIL_DISEASES[0]}:1"
    assert hits[0].bm25_rank == 1 and hits[0].dense_rank is not None
    assert all(h.score > 0 for h in hits)
    assert retriever.text(hits[0].card_id).startswith("GWAS studies mapped")
    kind, ids, _ = retriever.card(hits[0].card_id)
    assert kind == "gwas" and "GCST0003" in ids
    settings = retriever.settings()
    assert settings["embedder"]["digest"] == "sha256:mock"
    assert settings["fusion"] == {
        "method": "rrf",
        "k": 60,
        "candidates": 100,
        "top_k": 10,
    }
    retriever.close()
    assert not embedder.closed  # injected embedder is not ours to close


def test_retriever_guards(
    rag_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(FileNotFoundError, match="build-index"):
        ri.HybridRetriever(tmp_path, HashEmbedder())
    with pytest.raises(ValueError, match="digest"):
        ri.HybridRetriever(rag_dir, HashEmbedder(digest="other"))
    # An index without llama-server settings (e.g. built with Ollama).
    with pytest.raises(ValueError, match="cannot be started"):
        ri.HybridRetriever(rag_dir)
    created: list[HashEmbedder] = []

    def factory(config: EmbedderConfig) -> HashEmbedder:
        created.append(HashEmbedder(config.model, digest="stale"))
        return created[-1]

    monkeypatch.setattr(ri, "LlamaServerEmbedder", factory)
    configured = tmp_path / "configured"
    configured.mkdir()
    for path in rag_dir.iterdir():
        (configured / path.name).write_bytes(path.read_bytes())
    meta_path = configured / ri.INDEX_META_NAME
    meta = json.loads(meta_path.read_text())
    meta["embedder"]["config"] = EMBED_CONFIG.model_dump(mode="json")
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="rebuild"):
        ri.HybridRetriever(configured)
    assert created[0].model == EMBED_CONFIG.model and created[0].closed

    copy = tmp_path / "copy"
    copy.mkdir()
    for path in rag_dir.iterdir():
        (copy / path.name).write_bytes(path.read_bytes())
    changed = rc.read_cards(copy / rc.CARDS_NAME).to_pylist()
    changed[0]["text"] += " edited"
    rc.write_cards(changed, copy / rc.CARDS_NAME)
    with pytest.raises(ValueError, match="changed since"):
        ri.HybridRetriever(copy, HashEmbedder())


# ---------------------------------------------------------------- CLI


runner = CliRunner()


def test_cli_build_cards_and_index(
    store_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "rag"
    result = runner.invoke(
        cli.app, ["build-cards", "--store", str(store_path), "--rag-dir", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert "gwas:" in result.output and (out / rc.CARDS_NAME).exists()

    made: list[Path] = []

    def fake(models_config: Path) -> HashEmbedder:
        made.append(models_config)
        return HashEmbedder(digest="" if "absent" in models_config.name else "dg")

    monkeypatch.setattr(cli, "make_embedder", fake)
    result = runner.invoke(
        cli.app, ["build-index", "--rag-dir", str(out), "--batch-size", "8"]
    )
    assert result.exit_code == 0, result.output
    assert "mock-embed (dg" in result.output
    assert (out / ri.INDEX_META_NAME).exists()
    absent = tmp_path / "absent.yaml"
    absent.write_text("models: []\n")
    result = runner.invoke(
        cli.app,
        ["build-index", "--rag-dir", str(out), "--models-config", str(absent)],
    )
    assert result.exit_code == 2 and "download its GGUF" in result.output
    assert made == [Path("configs/models.yaml"), absent]

    def broken(models_config: Path) -> HashEmbedder:
        raise ValueError("no 'embedder' block")

    monkeypatch.setattr(cli, "make_embedder", broken)
    result = runner.invoke(cli.app, ["build-index", "--rag-dir", str(out)])
    assert result.exit_code == 2 and "no 'embedder' block" in result.output


def test_make_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    import targetbench.rag.embed as re_

    monkeypatch.setattr(
        "targetbench.llama_server.ServerConfig.build", lambda self: FakeServer()
    )
    embedder = cli.make_embedder(ROOT / "configs" / "models.yaml")
    assert isinstance(embedder, re_.LlamaServerEmbedder)
    assert embedder.doc_prefix == "search_document: "
    assert str(embedder._http.base_url).startswith("http://127.0.0.1:5556")
    embedder.close()
