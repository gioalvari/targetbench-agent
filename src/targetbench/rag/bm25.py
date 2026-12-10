"""A small BM25 (Okapi) index with numpy postings.

Tokens are lower-cased ``\\w+`` runs (letters, digits and underscores, so
identifiers such as ``MONDO_0005148`` or ``ENSG00000169174`` stay whole);
pure-digit tokens (scores, counts, positions) and a short list of English
stop words are dropped. Scoring follows Lucene's BM25 with
``idf = ln(1 + (N - df + 0.5) / (df + 0.5))``.
"""

import re
from array import array
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

TOKEN_RE = re.compile(r"\w+")
_STOPWORDS = """
    a an and are as at be by does for from has have in is it its of on or
    that the their this to was which with what who whose than then these
    those there do did into
"""
STOPWORDS = frozenset(_STOPWORDS.split())
VOCAB_NAME = "bm25_vocab.txt"
POSTINGS_NAME = "bm25.npz"


def tokenize(text: str) -> list[str]:
    """Split a text into BM25 terms.

    Parameters
    ----------
    text : str
        Card or query text.

    Returns
    -------
    list[str]
        Lower-cased terms, without pure-digit tokens and stop words.
    """
    return [
        t
        for t in TOKEN_RE.findall(text.lower())
        if not t.isdigit() and t not in STOPWORDS
    ]


class BM25:
    """Inverted index with BM25 scoring.

    Parameters
    ----------
    vocab : Sequence[str]
        Terms; term ``i`` owns postings ``indptr[i]:indptr[i + 1]``.
    indptr : numpy.ndarray
        Posting offsets per term (length ``len(vocab) + 1``).
    doc_ids : numpy.ndarray
        Document index of each posting.
    tfs : numpy.ndarray
        Term frequency of each posting.
    doc_len : numpy.ndarray
        Terms per document.
    k1 : float, default 1.2
        Term-frequency saturation.
    b : float, default 0.75
        Length normalisation.
    """

    def __init__(
        self,
        vocab: Sequence[str],
        indptr: np.ndarray,
        doc_ids: np.ndarray,
        tfs: np.ndarray,
        doc_len: np.ndarray,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        self.vocab = list(vocab)
        self.term_index = {t: i for i, t in enumerate(self.vocab)}
        self.indptr = indptr
        self.doc_ids = doc_ids
        self.tfs = tfs
        self.doc_len = doc_len
        self.k1 = k1
        self.b = b
        self.n_docs = len(doc_len)
        df = np.diff(indptr).astype(np.float64)
        self.idf = np.log1p((self.n_docs - df + 0.5) / (df + 0.5))
        avg = float(doc_len.mean()) if self.n_docs else 1.0
        self._norm = (k1 * (1 - b + b * doc_len / max(avg, 1e-9))).astype(np.float32)

    @classmethod
    def build(cls, texts: Sequence[str], k1: float = 1.2, b: float = 0.75) -> "BM25":
        """Index a corpus.

        Parameters
        ----------
        texts : Sequence[str]
            Documents in corpus order.
        k1, b : float
            BM25 parameters.

        Returns
        -------
        BM25
            Index over ``texts``.
        """
        term_index: dict[str, int] = {}
        terms, docs, freqs = array("i"), array("i"), array("i")
        doc_len = np.zeros(len(texts), dtype=np.int32)
        for d, text in enumerate(texts):
            counts = Counter(tokenize(text))
            doc_len[d] = sum(counts.values())
            for term, tf in counts.items():
                terms.append(term_index.setdefault(term, len(term_index)))
                docs.append(d)
                freqs.append(tf)
        term_arr = np.frombuffer(terms, dtype=np.int32)
        order = np.argsort(term_arr, kind="stable")
        indptr = np.zeros(len(term_index) + 1, dtype=np.int64)
        np.cumsum(np.bincount(term_arr, minlength=len(term_index)), out=indptr[1:])
        vocab = [""] * len(term_index)
        for term, i in term_index.items():
            vocab[i] = term
        return cls(
            vocab,
            indptr,
            np.frombuffer(docs, dtype=np.int32)[order],
            np.frombuffer(freqs, dtype=np.int32)[order],
            doc_len,
            k1,
            b,
        )

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every document for a query.

        Parameters
        ----------
        query : str
            Query text (each distinct term counted once).

        Returns
        -------
        numpy.ndarray
            One float32 score per document.
        """
        out = np.zeros(self.n_docs, dtype=np.float32)
        for term in dict.fromkeys(tokenize(query)):
            i = self.term_index.get(term)
            if i is None:
                continue
            span = slice(self.indptr[i], self.indptr[i + 1])
            docs = self.doc_ids[span]
            tf = self.tfs[span].astype(np.float32)
            out[docs] += self.idf[i] * tf * (self.k1 + 1) / (tf + self._norm[docs])
        return out

    def top(self, query: str, n: int) -> list[tuple[int, float]]:
        """Best documents for a query.

        Parameters
        ----------
        query : str
            Query text.
        n : int
            Maximum results.

        Returns
        -------
        list[tuple[int, float]]
            ``(document index, score)``, best first, ties by index; documents
            sharing no term with the query are left out.
        """
        return top_n(self.scores(query), n, positive_only=True)

    def save(self, directory: Path) -> None:
        """Write the index to ``directory``.

        Parameters
        ----------
        directory : Path
            Output directory (vocabulary and postings files).
        """
        directory.mkdir(parents=True, exist_ok=True)
        (directory / VOCAB_NAME).write_text("\n".join(self.vocab) + "\n")
        np.savez(
            directory / POSTINGS_NAME,
            indptr=self.indptr,
            doc_ids=self.doc_ids,
            tfs=self.tfs,
            doc_len=self.doc_len,
            params=np.array([self.k1, self.b]),
        )

    @classmethod
    def load(cls, directory: Path) -> "BM25":
        """Read an index written by :meth:`save`.

        Parameters
        ----------
        directory : Path
            Index directory.

        Returns
        -------
        BM25
            Loaded index.
        """
        vocab = (directory / VOCAB_NAME).read_text().splitlines()
        with np.load(directory / POSTINGS_NAME) as data:
            k1, b = (float(x) for x in data["params"])
            return cls(
                vocab,
                data["indptr"],
                data["doc_ids"],
                data["tfs"],
                data["doc_len"],
                k1,
                b,
            )

    def stats(self) -> dict[str, float]:
        """Size of the index.

        Returns
        -------
        dict
            ``k1``, ``b``, number of terms and postings, mean document length.
        """
        return {
            "k1": self.k1,
            "b": self.b,
            "n_terms": len(self.vocab),
            "n_postings": int(self.indptr[-1]),
            "mean_doc_len": round(float(self.doc_len.mean()), 2)
            if self.n_docs
            else 0.0,
        }


def top_n(
    scores: np.ndarray, n: int, positive_only: bool = False
) -> list[tuple[int, float]]:
    """Indices of the ``n`` highest scores, ties broken by index.

    Parameters
    ----------
    scores : numpy.ndarray
        One score per document.
    n : int
        Maximum results.
    positive_only : bool, default False
        Drop scores <= 0.

    Returns
    -------
    list[tuple[int, float]]
        ``(index, score)``, best first.
    """
    if n <= 0 or len(scores) == 0:
        return []
    n = min(n, len(scores))
    candidates = np.argpartition(-scores, n - 1)[:n]
    # Include every document tied with the n-th score so ties break by index.
    threshold = scores[candidates].min()
    candidates = np.flatnonzero(scores >= threshold)
    order = np.lexsort((candidates, -scores[candidates]))
    chosen = candidates[order][:n]
    return [
        (int(i), float(scores[i])) for i in chosen if not positive_only or scores[i] > 0
    ]
