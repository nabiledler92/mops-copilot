"""The three shapes that flow through the RAG pipeline: a whole document, a chunk
of one, and a chunk returned by search with its score."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    """One source document, as read from disk.

    ``doc_id`` is the ID that answers cite and that the eval set's ``source_ids`` use,
    such as ``pb_webinar``. ``body`` is the text without front matter.
    """

    doc_id: str
    title: str
    doc_type: str
    body: str
    metadata: dict[str, Any] = field(default_factory=dict)
    source_path: str = ""


@dataclass(frozen=True)
class Chunk:
    """A piece of a document small enough to embed and to show as a source.

    ``chunk_id`` is ``f"{doc_id}#{index:03d}"``, so IDs sort in reading order.
    ``section`` is the nearest markdown heading above the chunk, if any.
    """

    chunk_id: str
    doc_id: str
    index: int
    text: str
    title: str = ""
    doc_type: str = ""
    section: str | None = None


@dataclass(frozen=True)
class Hit:
    """A chunk returned by search. ``score`` is cosine similarity: higher is closer."""

    chunk: Chunk
    score: float

    def as_dict(self) -> dict[str, Any]:
        """Plain dict, so hits show up readably in LangSmith traces and Streamlit."""
        c = self.chunk
        return {
            "chunk_id": c.chunk_id,
            "doc_id": c.doc_id,
            "title": c.title,
            "section": c.section,
            "score": round(self.score, 4),
            "text": c.text,
        }
