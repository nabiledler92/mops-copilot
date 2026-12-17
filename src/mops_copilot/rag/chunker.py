"""Split a document into chunks for embedding.

Sections (a heading plus its text) are kept whole when they fit, and small ones are
packed together. A section that is too long is cut into overlapping windows. The spec
is in ``specs/phase2_rag.md``; ``tests/rag/test_chunker.py`` checks it.
"""

from __future__ import annotations

from mops_copilot.rag.models import Chunk, Document

# Chosen by experiment on the 30-question docs slice (Phase 3): 600/100 gave the best
# retrieval (hit 1.00, recall 0.98) against 1200/150 (0.96, 0.92) and 400/80 (0.92, 0.88).
# At 1200 the whole metrics glossary was one chunk, so a question about one metric missed it.
DEFAULT_MAX_CHARS = 600
DEFAULT_OVERLAP = 100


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

    # A body that fits is one chunk. Its section is the heading it starts with, if any.
    if len(body) <= max_chars:
        return [
            Chunk(f"{doc.doc_id}#000", doc.doc_id, 0, body, doc.title, doc.doc_type, sections[0][0])
        ]

    # Step 2: cut one section that is too long into overlapping windows.
    def split_long(text: str) -> list[str]:
        """Return windows of at most max_chars. Each window ends at the last paragraph
        break that fits, else the last line break, else exactly at max_chars. The next
        window starts ``overlap`` characters before that end, moved forward to the
        start of a word (keeping at least overlap // 2 characters)."""
        windows: list[str] = []
        start = 0
        while len(text) - start > max_chars:
            limit = start + max_chars
            end = limit  # mid-line cut, used only if no break fits
            for sep in ("\n\n", "\n"):
                # Search after start + overlap so the next window always moves forward.
                cut = text.rfind(sep, start + overlap + 1, limit)
                if cut != -1:
                    end = cut
                    break
            windows.append(text[start:end])
            start = end - overlap
            if not text[start - 1].isspace():  # we landed inside a word
                for i in range(start, end - overlap // 2):
                    if text[i].isspace():
                        start = i + 1
                        break
        windows.append(text[start:])
        return windows

    # Step 3: pack neighbouring sections that fit; long sections get their own windows.
    pieces: list[tuple[str | None, str]] = []
    buf = ""
    buf_heading: str | None = None
    for sec_heading, sec_text in sections:
        if len(sec_text) > max_chars:
            if buf:
                pieces.append((buf_heading, buf))
                buf = ""
            pieces.extend((sec_heading, w) for w in split_long(sec_text))
            continue
        candidate = buf + "\n\n" + sec_text if buf else sec_text
        if len(candidate) <= max_chars:
            if not buf:
                buf_heading = sec_heading
            buf = candidate
        else:
            pieces.append((buf_heading, buf))
            buf, buf_heading = sec_text, sec_heading
    if buf:
        pieces.append((buf_heading, buf))

    pieces = [(sec, text.strip()) for sec, text in pieces if text.strip()]

    # Step 4: number the pieces and turn them into chunks.
    return [
        Chunk(f"{doc.doc_id}#{i:03d}", doc.doc_id, i, text, doc.title, doc.doc_type, sec)
        for i, (sec, text) in enumerate(pieces)
    ]
