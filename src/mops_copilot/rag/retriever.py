"""Find the chunks closest to a question.

Two pieces, both checked by ``tests/rag/test_retriever.py``:

- ``cosine_top_k``: plain Python over vectors in memory. It is the reference that
  the database search must agree with, and the one to rebuild in a live-coding
  interview.
- ``PgRetriever.search``: the same ranking done by pgvector in Postgres.

Phase 3 adds hybrid search (``specs/phase3_hybrid.md``), checked by
``tests/rag/test_hybrid.py``:

- ``reciprocal_rank_fusion``: merge several rankings into one. Pure Python.
- ``PgRetriever.keyword_search``: Postgres full-text search over the chunk text.
- ``PgRetriever.hybrid_search``: vector and keyword rankings, fused.

The full spec is in ``specs/phase2_rag.md``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import psycopg

from mops_copilot.rag import store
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


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60
) -> list[tuple[str, float]]:
    """Merge rankings of chunk IDs (best first) into one, by reciprocal rank fusion.

    Contract:

    1. An ID at 1-based position ``r`` in a ranking adds ``1 / (k + r)`` to its score.
    2. An ID in several rankings gets the sum. An ID repeated inside one ranking
       counts once, at its first (best) position.
    3. The result is ``(chunk_id, score)`` pairs, highest score first; equal scores
       are ordered by ``chunk_id`` ascending.
    4. No rankings, or only empty ones, give ``[]``.
    5. ``k < 0`` raises ``ValueError``.
    """
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for position, chunk_id in enumerate(ranking, start=1):
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + position)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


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
        if k <= 0:
            return []

        vector = store.to_vector_literal(self.embedder.embed_query(query))
        rows = self.conn.execute(
            """
            select chunk_id, doc_id, chunk_index, title, doc_type, section, text,
                   1 - (embedding <=> %(vector)s::vector) as score
            from mops.doc_chunks
            where embedding_model = %(model)s
            order by score desc, chunk_id
            limit %(k)s
            """,
            {"vector": vector, "model": self.embedder.name, "k": k},
        ).fetchall()

        return [
            Hit(
                Chunk(
                    chunk_id=row[0],
                    doc_id=row[1],
                    index=row[2],
                    text=row[6],
                    title=row[3],
                    doc_type=row[4],
                    section=row[5],
                ),
                float(row[7]),
            )
            for row in rows
        ]

    def keyword_search(self, query: str, k: int) -> list[Hit]:
        """Return up to ``k`` chunks that share words with ``query``, by full-text search.

        Contract:

        1. Only rows whose ``embedding_model`` equals ``self.embedder.name`` count.
        2. A chunk matches when its text contains ANY word of the query, after Postgres's
           English stemming and stop-word removal ("reminders" matches "reminder";
           "what", "is" and "the" match nothing). A query of only stop words gives ``[]``.
        3. Matches are ordered by ``ts_rank_cd`` of the chunk text against the query,
           highest first, then ``chunk_id`` ascending.
        4. ``score`` is still cosine similarity to the query, as in ``search``, NOT the
           text rank, so ``min_score`` means the same thing in hybrid mode.
        5. ``k <= 0`` gives ``[]`` without querying the database.
        6. Pass the query text and vector as query parameters, never pasted into the SQL.
        """
        if k <= 0:
            return []

        vector = store.to_vector_literal(self.embedder.embed_query(query))
        rows = self.conn.execute(
            """
            with q as (
                select replace(plainto_tsquery('english', %(query)s)::text, '&', '|')::tsquery
                       as terms
            )
            select chunk_id, doc_id, chunk_index, title, doc_type, section, text,
                   1 - (embedding <=> %(vector)s::vector) as score
            from mops.doc_chunks, q
            where embedding_model = %(model)s
              and to_tsvector('english', text) @@ q.terms
            order by ts_rank_cd(to_tsvector('english', text), q.terms) desc, chunk_id
            limit %(k)s
            """,
            {"query": query, "vector": vector, "model": self.embedder.name, "k": k},
        ).fetchall()

        return [
            Hit(
                Chunk(
                    chunk_id=row[0],
                    doc_id=row[1],
                    index=row[2],
                    text=row[6],
                    title=row[3],
                    doc_type=row[4],
                    section=row[5],
                ),
                float(row[7]),
            )
            for row in rows
        ]

    def hybrid_search(self, query: str, k: int, candidates: int = 20) -> list[Hit]:
        """Fuse the vector and keyword rankings and return the best ``k`` chunks.

        Contract:

        1. Take the top ``candidates`` from ``self.search`` and from
           ``self.keyword_search``, and fuse their chunk IDs with
           ``reciprocal_rank_fusion`` (default ``k=60``), vector ranking first.
        2. Return the first ``k`` fused chunks as the ``Hit`` objects those searches
           returned (so ``score`` is cosine similarity), in fused order.
        3. ``k <= 0`` gives ``[]`` without searching.
        """
        if k <= 0:
            return []
        vector_hits = self.search(query, candidates)
        keyword_hits = self.keyword_search(query, candidates)
        fused = reciprocal_rank_fusion(
            [
                [hit.chunk.chunk_id for hit in vector_hits],
                [hit.chunk.chunk_id for hit in keyword_hits],
            ]
        )
        by_id = {hit.chunk.chunk_id: hit for hit in [*keyword_hits, *vector_hits]}
        return [by_id[chunk_id] for chunk_id, _score in fused[:k]]
