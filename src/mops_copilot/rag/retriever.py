"""YOURS TO WRITE: find the chunks closest to a question.

Two pieces, both checked by ``tests/rag/test_retriever.py``:

- ``cosine_top_k``: plain Python over vectors in memory. It is the reference that
  the database search must agree with, and the one to rebuild in a live-coding
  interview.
- ``PgRetriever.search``: the same ranking done by pgvector in Postgres.

The full spec is in ``specs/phase2_rag.md``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import psycopg

from mops_copilot.rag.embed import Embedder
from mops_copilot.rag.models import Chunk, Hit


def cosine_top_k(
    query: Sequence[float],
    candidates: Sequence[tuple[Chunk, Sequence[float]]],
    k: int,
) -> list[Hit]:
    """Rank ``candidates`` by cosine similarity to ``query`` and return the best ``k``.

    Contract:

    1. ``score`` is the cosine similarity, ``dot(a, b) / (|a| * |b|)``; vectors do not
       have to be normalised. A zero vector on either side scores 0.0.
    2. Hits are sorted by score, highest first; equal scores are ordered by
       ``chunk_id`` ascending, so results are deterministic.
    3. ``k <= 0`` gives ``[]``; ``k`` larger than the number of candidates gives
       them all.
    4. Vectors of different lengths raise ``ValueError``.
    """
    if k <= 0:
        return []

    def norm(v: Sequence[float]) -> float:
        return math.sqrt(sum(x * x for x in v))

    q_norm = norm(query)
    hits: list[Hit] = []
    for chunk, vector in candidates:
        if len(vector) != len(query):
            raise ValueError(
                f"{chunk.chunk_id}: vector has {len(vector)} values, query has {len(query)}"
            )
        v_norm = norm(vector)
        if q_norm == 0 or v_norm == 0:
            score = 0.0
        else:
            dot = sum(a * b for a, b in zip(query, vector, strict=True))
            score = dot / (q_norm * v_norm)
        hits.append(Hit(chunk, score))

    hits.sort(key=lambda h: (-h.score, h.chunk.chunk_id))
    return hits[:k]


class PgRetriever:
    """Search ``mops.doc_chunks`` with pgvector.

    ``conn`` comes from ``mops_copilot.rag.store.connect``, which sets the
    search_path so ``vector`` and the ``<=>`` operator resolve on Supabase too.
    """

    def __init__(self, conn: psycopg.Connection, embedder: Embedder) -> None:
        self.conn = conn
        self.embedder = embedder

    def search(self, query: str, k: int) -> list[Hit]:
        """Embed ``query`` and return the ``k`` closest chunks as ``Hit`` objects.

        Contract:

        1. Only rows whose ``embedding_model`` equals ``self.embedder.name`` count.
        2. ``score`` is cosine similarity, ``1 - (embedding <=> query_vector)``.
        3. Order and ties match ``cosine_top_k`` over the same rows: highest score
           first, then ``chunk_id`` ascending.
        4. ``k <= 0`` gives ``[]`` without querying the database.
        5. Pass the query vector as a query parameter (``store.to_vector_literal``
           turns a list of floats into pgvector's text form), never by pasting it
           into the SQL string.
        """
        raise NotImplementedError("PgRetriever.search: yours to write, see specs/phase2_rag.md")
