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

    # Step 1: break the body into sections at heading lines.
    # Each section is (heading text or None, section text).
    sections: list[tuple[str | None, str]] = []
    current: list[str] = []  # lines of the section being built
    heading: str | None = None  # heading of the section being built

    for line in body.splitlines():
        if line.startswith("#"):
            # A new heading: save the section we were building, if it has text.
            text = "\n".join(current).strip()
            if text:
                sections.append((heading, text))
            # Start the new section with the heading line itself.
            current = [line]
            heading = line.lstrip("#").strip()
        else:
            current.append(line)

    # The loop ends without seeing another heading, so save the last section.
    text = "\n".join(current).strip()
    if text:
        sections.append((heading, text))

        # Step 3: split one piece of text that is too long.

    def split_long(text: str) -> list[str]:
        """Return pieces of at most max_chars: split by paragraphs, then lines,
        and only cut by characters when a single line is too long."""
        if len(text) <= max_chars:
            return [text]

        for sep in ("\n\n", "\n"):
            parts = [p for p in text.split(sep) if p.strip()]
            if len(parts) > 1:
                out: list[str] = []
                acc = ""
                for part in parts:
                    for piece in split_long(part):
                        candidate = acc + sep + piece if acc else piece
                        if len(candidate) <= max_chars:
                            acc = candidate
                        else:
                            if acc:
                                out.append(acc)
                            acc = piece
                if acc:
                    out.append(acc)
                return out

        cuts: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            cuts.append(text[start:end])
            if end == len(text):
                break
            start = end - overlap
        return cuts

    # Step 2: pack neighbouring sections (or pieces of long ones) while they fit.
    pieces: list[tuple[str | None, str]] = []
    buf = ""
    buf_heading: str | None = None
    for sec_heading, sec_text in sections:
        for part in split_long(sec_text):
            candidate = buf + "\n\n" + part if buf else part
            if len(candidate) <= max_chars:
                if not buf:
                    buf_heading = sec_heading
                buf = candidate
            else:
                pieces.append((buf_heading, buf))
                buf, buf_heading = part, sec_heading
    if buf:
        pieces.append((buf_heading, buf))

    pieces = [(sec, text.strip()) for sec, text in pieces if text.strip()]

    # Step 4: number the pieces and turn them into chunks.
    return [
        Chunk(f"{doc.doc_id}#{i:03d}", doc.doc_id, i, text, doc.title, doc.doc_type, sec)
        for i, (sec, text) in enumerate(pieces)
    ]
