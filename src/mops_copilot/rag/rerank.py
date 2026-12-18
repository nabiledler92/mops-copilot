"""Rerank retrieved chunks with a cross-encoder.

Vector search embeds the question and each chunk separately, then compares the two
vectors. A cross-encoder reads the question and one chunk together and scores how
well that chunk answers it. That is slower (one model call per chunk), so it only
runs on a shortlist: fetch ``candidates`` chunks by vector search, rerank them and
keep the best ``k``.

``CrossEncoderReranker`` runs an open Hugging Face model on your machine.
``OverlapReranker`` needs no download; it is for tests and offline runs.

Reranking changes the order, not the score: each ``Hit`` keeps its cosine score, so
``min_score`` means the same thing with or without a reranker.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from mops_copilot.rag.models import Chunk, Hit

DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-base"
DEFAULT_CANDIDATES = 20

Retrieve = Callable[[str, int], list[Hit]]


class Reranker(Protocol):
    @property
    def name(self) -> str: ...

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """One relevance score per passage: higher means it answers ``query`` better."""
        ...


def passage(chunk: Chunk) -> str:
    """The text the reranker reads for a chunk: its document title, section and text.

    The title often carries what the chunk is about ("Brightlane partnership:
    results"), which the chunk text alone may not repeat.
    """
    head = " / ".join(part for part in (chunk.title, chunk.section) if part)
    return f"{head}\n\n{chunk.text}" if head else chunk.text


class CrossEncoderReranker:
    """A sentence-transformers cross-encoder from the Hugging Face Hub, run locally.

    The first use downloads the model (about 1.1 GB for bge-reranker-base) into the
    Hugging Face cache.
    """

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL, batch_size: int = 16) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - depends on the extra
            raise SystemExit(
                "sentence-transformers is not installed. Run `uv sync --all-extras`, "
                "or use RERANKER=overlap to try reranking without it."
            ) from exc
        self._model: Any = CrossEncoder(model_name)
        self._name = model_name
        self.batch_size = batch_size

    @property
    def name(self) -> str:
        return self._name

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        pairs = [(query, p) for p in passages]
        scores = self._model.predict(pairs, batch_size=self.batch_size)
        return [float(s) for s in scores]


_WORD = re.compile(r"[a-z0-9$%.]+")


class OverlapReranker:
    """Share of the question's words (3+ characters) that appear in the passage.

    Crude, but deterministic and offline, so tests and dry runs need no model.
    """

    @property
    def name(self) -> str:
        return "overlap"

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        words = {w for w in _WORD.findall(query.lower()) if len(w) >= 3}
        if not words:
            return [0.0 for _ in passages]
        return [len(words & set(_WORD.findall(p.lower()))) / len(words) for p in passages]


def make_reranker(kind: str, model_name: str = DEFAULT_RERANK_MODEL) -> Reranker:
    if kind == "overlap":
        return OverlapReranker()
    if kind == "hf":
        return CrossEncoderReranker(model_name)
    raise ValueError(f"unknown reranker {kind!r}: use 'hf' or 'overlap'")


def rerank(query: str, hits: Sequence[Hit], reranker: Reranker, k: int) -> list[Hit]:
    """Reorder ``hits`` by the reranker's score and return the best ``k``.

    Ties keep a stable order by ``chunk_id``. The hits themselves, cosine scores
    included, are returned unchanged.
    """
    if k <= 0 or not hits:
        return []
    scores = reranker.score(query, [passage(h.chunk) for h in hits])
    if len(scores) != len(hits):
        raise ValueError(f"reranker gave {len(scores)} scores for {len(hits)} hits")
    order = sorted(range(len(hits)), key=lambda i: (-scores[i], hits[i].chunk.chunk_id))
    return [hits[i] for i in order[:k]]


def reranking(
    retrieve: Retrieve, reranker: Reranker, candidates: int = DEFAULT_CANDIDATES
) -> Retrieve:
    """Wrap a retrieve function: fetch ``max(k, candidates)`` hits, rerank, keep ``k``."""

    def retrieve_reranked(query: str, k: int) -> list[Hit]:
        if k <= 0:
            return []
        return rerank(query, retrieve(query, max(k, candidates)), reranker, k)

    return retrieve_reranked
