from __future__ import annotations

import psycopg
import pytest

from mops_copilot.rag import store
from mops_copilot.rag.embed import HashEmbedder
from mops_copilot.rag.ingest import ingest
from mops_copilot.rag.models import Chunk, Document


def test_vector_literal() -> None:
    assert store.to_vector_literal([1, 0.5, -2]) == "[1.0,0.5,-2.0]"


def test_replace_and_load_round_trip(db: psycopg.Connection) -> None:
    chunks = [Chunk(f"d#{i:03d}", "d", i, f"text {i}", "T", "brief", None) for i in range(3)]
    vectors = [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]
    assert store.replace_chunks(db, "pytest-a", chunks, vectors) == 3
    loaded = store.load_chunks(db, "pytest-a")
    assert [c for c, _ in loaded] == chunks
    assert [x for _, v in loaded for x in v] == pytest.approx([x for v in vectors for x in v])

    store.replace_chunks(db, "pytest-a", chunks[:1], vectors[:1])  # replaces, not appends
    assert len(store.load_chunks(db, "pytest-a")) == 1
    store.ensure_schema(db)  # safe to run again


def test_mismatched_lengths_are_rejected(db: psycopg.Connection) -> None:
    with pytest.raises(ValueError):
        store.replace_chunks(db, "pytest-a", [], [[1.0]])


def _one_chunk_per_paragraph(doc: Document, max_chars: int, overlap: int) -> list[Chunk]:
    paras = [p.strip() for p in doc.body.split("\n\n") if p.strip()]
    return [
        Chunk(f"{doc.doc_id}#{i:03d}", doc.doc_id, i, p, doc.title) for i, p in enumerate(paras)
    ]


def test_ingest_stores_every_chunk(db: psycopg.Connection, embedder: HashEmbedder) -> None:
    docs = [
        Document("a", "A", "brief", "One.\n\nTwo."),
        Document("b", "B", "brief", "Three."),
    ]
    report = ingest(db, embedder, docs, chunk_fn=_one_chunk_per_paragraph)
    assert (report.documents, report.chunks, report.per_doc) == (2, 3, {"a": 2, "b": 1})
    assert [c.chunk_id for c, _ in store.load_chunks(db, "pytest-hash")] == [
        "a#000",
        "a#001",
        "b#000",
    ]


def test_duplicate_doc_ids_are_rejected(db: psycopg.Connection, embedder: HashEmbedder) -> None:
    docs = [Document("a", "A", "brief", "x"), Document("a", "A2", "brief", "y")]
    with pytest.raises(ValueError, match="duplicate"):
        ingest(db, embedder, docs, chunk_fn=_one_chunk_per_paragraph)
