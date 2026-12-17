"""Load documents, chunk them, embed the chunks and store them in pgvector."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import psycopg

from mops_copilot.rag import store
from mops_copilot.rag.chunker import DEFAULT_MAX_CHARS, DEFAULT_OVERLAP, chunk_document
from mops_copilot.rag.embed import Embedder
from mops_copilot.rag.models import Chunk, Document

ChunkFn = Callable[[Document, int, int], list[Chunk]]


@dataclass(frozen=True)
class IngestReport:
    model: str
    documents: int
    chunks: int
    per_doc: dict[str, int]


def ingest(
    conn: psycopg.Connection,
    embedder: Embedder,
    docs: Iterable[Document],
    chunk_fn: ChunkFn = chunk_document,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
) -> IngestReport:
    """Replace the stored chunks for this embedder with freshly chunked ``docs``."""
    chunks: list[Chunk] = []
    per_doc: dict[str, int] = {}
    seen: set[str] = set()
    for doc in docs:
        if doc.doc_id in seen:
            raise ValueError(f"duplicate doc_id {doc.doc_id!r} ({doc.source_path})")
        seen.add(doc.doc_id)
        doc_chunks = chunk_fn(doc, max_chars, overlap)
        per_doc[doc.doc_id] = len(doc_chunks)
        chunks.extend(doc_chunks)
    vectors = embedder.embed_documents([c.text for c in chunks]) if chunks else []
    store.ensure_schema(conn)
    store.replace_chunks(conn, embedder.name, chunks, vectors)
    return IngestReport(embedder.name, len(per_doc), len(chunks), per_doc)
