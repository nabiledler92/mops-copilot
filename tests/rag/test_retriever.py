"""Acceptance tests for YOUR retriever (src/mops_copilot/rag/retriever.py).

Marked xfail while the functions raise NotImplementedError; delete the marker
once they pass.
"""

from __future__ import annotations

import math

import psycopg
import pytest

from mops_copilot.rag import store
from mops_copilot.rag.embed import HashEmbedder
from mops_copilot.rag.models import Chunk, Document
from mops_copilot.rag.retriever import PgRetriever, cosine_top_k

pytestmark = pytest.mark.xfail(
    raises=NotImplementedError, reason="the retriever is yours to write", strict=False
)


def chunk(cid: str) -> Chunk:
    return Chunk(cid, cid.split("#")[0], 0, f"text of {cid}")


CANDIDATES: list[tuple[Chunk, list[float]]] = [
    (chunk("c#000"), [0.0, 1.0]),
    (chunk("a#000"), [1.0, 0.0]),
    (chunk("d#000"), [-1.0, 0.0]),
    (chunk("b#000"), [0.7, 0.7]),
]


def test_ranks_by_cosine_similarity() -> None:
    hits = cosine_top_k([1.0, 0.0], CANDIDATES, k=4)
    assert [h.chunk.chunk_id for h in hits] == ["a#000", "b#000", "c#000", "d#000"]
    assert [h.score for h in hits] == pytest.approx([1.0, math.sqrt(0.5), 0.0, -1.0])


def test_vectors_need_not_be_normalised() -> None:
    hits = cosine_top_k([5.0, 0.0], [(chunk("a#000"), [2.0, 0.0])], k=1)
    assert hits[0].score == pytest.approx(1.0)


def test_zero_vectors_score_zero() -> None:
    assert cosine_top_k([0.0, 0.0], CANDIDATES[:1], k=1)[0].score == 0.0
    assert cosine_top_k([1.0, 0.0], [(chunk("z#000"), [0.0, 0.0])], k=1)[0].score == 0.0


def test_ties_are_broken_by_chunk_id() -> None:
    same = [
        (chunk("x#002"), [1.0, 1.0]),
        (chunk("x#000"), [2.0, 2.0]),
        (chunk("x#001"), [1.0, 1.0]),
    ]
    hits = cosine_top_k([1.0, 1.0], same, k=3)
    assert [h.chunk.chunk_id for h in hits] == ["x#000", "x#001", "x#002"]


@pytest.mark.parametrize(("k", "n"), [(0, 0), (-1, 0), (2, 2), (10, 4)])
def test_k_limits(k: int, n: int) -> None:
    assert len(cosine_top_k([1.0, 0.0], CANDIDATES, k=k)) == n


def test_mismatched_lengths_are_rejected() -> None:
    with pytest.raises(ValueError):
        cosine_top_k([1.0, 0.0, 0.0], CANDIDATES, k=1)


# PgRetriever: pgvector must agree with cosine_top_k over the same rows.

TEXTS = {
    "pb_webinar": "Send three webinar reminder emails: a day before, an hour before, at start.",
    "pm_meta_test": "The Meta lookalike test was stopped early: CPL was 316 dollars.",
    "brief_c06": "The Fixing Pipeline Attribution webinar had a registration goal of 350.",
    "pb_outreach": "SDRs A/B test a short four-step sequence against the seven-step one.",
}


def _store(db: psycopg.Connection, embedder: HashEmbedder) -> list[tuple[Chunk, list[float]]]:
    docs = [Document(i, i.upper(), "brief", t) for i, t in TEXTS.items()]
    chunks = [Chunk(f"{d.doc_id}#000", d.doc_id, 0, d.body, d.title, d.doc_type) for d in docs]
    vectors = embedder.embed_documents([c.text for c in chunks])
    store.replace_chunks(db, embedder.name, chunks, vectors)
    # Same ids under another model name: these must never be returned.
    store.replace_chunks(db, "pytest-other", chunks, [[1.0] * len(v) for v in vectors])
    return store.load_chunks(db, embedder.name)


@pytest.mark.parametrize("query", ["webinar reminder emails", "why was the Meta test stopped"])
def test_pgvector_agrees_with_cosine_top_k(
    db: psycopg.Connection, embedder: HashEmbedder, query: str
) -> None:
    stored = _store(db, embedder)
    got = PgRetriever(db, embedder).search(query, k=3)
    want = cosine_top_k(embedder.embed_query(query), stored, k=3)
    assert [h.chunk for h in got] == [h.chunk for h in want]
    assert [h.score for h in got] == pytest.approx([h.score for h in want], abs=1e-5)


def test_non_positive_k_skips_the_database(embedder: HashEmbedder) -> None:
    class NoDb:
        def __getattr__(self, name: str) -> object:
            raise AssertionError("the database should not be queried")

    assert PgRetriever(NoDb(), embedder).search("anything", k=0) == []  # type: ignore[arg-type]
