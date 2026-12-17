"""YOURS TO WRITE: split a document into chunks for embedding.

The full spec is in ``specs/phase2_rag.md``; the tests in ``tests/rag/test_chunker.py``
check it. Until you write it, those tests show as xfail and ``mops-rag ingest`` stops
with NotImplementedError.
"""

from __future__ import annotations

from mops_copilot.rag.models import Chunk, Document

DEFAULT_MAX_CHARS = 1200
DEFAULT_OVERLAP = 150


def chunk_document(
    doc: Document,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Split ``doc.body`` into chunks of at most ``max_chars`` characters.

    Contract (each point has a test):

    1. An empty or whitespace-only body gives ``[]``.
    2. ``overlap`` must be ``>= 0`` and ``< max_chars``, else ``ValueError``.
    3. No chunk is longer than ``max_chars``, and none is empty or whitespace-only.
    4. A body that fits in ``max_chars`` gives exactly one chunk, whose text is the
       body with leading and trailing whitespace stripped.
    5. Markdown headings (lines starting with ``#``) are the preferred split points:
       a section (a heading line plus everything up to the next heading) that fits
       in ``max_chars`` is never cut in two. Small neighbouring sections may share a
       chunk.
    6. Inside a section that is too long, split between paragraphs (blank lines)
       first, then between lines, and only cut mid-line when one line is itself
       longer than ``max_chars``. Every paragraph of the body ends up in some chunk.
    7. When a section has to be cut, the next chunk starts by repeating the last
       ``overlap`` characters of the previous one (snapping to a word boundary may
       make it a little shorter, but keep at least ``overlap // 2``), so a sentence
       or word on the cut appears whole in at least one chunk.
    8. ``chunk_id`` is ``f"{doc.doc_id}#{i:03d}"`` with ``i`` counting from 0, and
       ``index == i``; ``doc_id``, ``title`` and ``doc_type`` are copied from the
       document; ``section`` is the text of the nearest heading above the chunk's
       start (without the ``#`` marks), or ``None``.
    9. The same input always gives the same output.
    """
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be >= 0 and < max_chars")

    body = doc.body.strip()
    if not body:
        return []

    if len(body) <= max_chars:
        section = None
        for line in body.splitlines():
            if line.startswith("#"):
                section = line.lstrip("#").strip()
                break
        return [
            Chunk(
                f"{doc.doc_id}#000",  # chunk_id
                doc.doc_id,  # doc_id
                0,  # index
                body,  # text
                doc.title,  # title
                doc.doc_type,  # doc_type
                section,  # section
            )
        ]

    raise NotImplementedError("splitting not written yet")
