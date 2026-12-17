"""Read source documents from disk: markdown with front matter, and PDF."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from mops_copilot.rag.models import Document

_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n?(.*)\Z", re.DOTALL)


def _parse_value(raw: str) -> Any:
    value = raw.strip()
    if value.startswith("[") and value.endswith("]"):
        return [v.strip() for v in value[1:-1].split(",") if v.strip()]
    return value


def parse_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Split ``key: value`` front matter between ``---`` lines from the body.

    Handles the flat keys and ``[a, b]`` lists the synthetic docs use; it is not a
    full YAML parser.
    """
    text = text.replace("\r\n", "\n")
    match = _FRONT_MATTER.match(text)
    if not match:
        return {}, text
    meta: dict[str, Any] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, _, raw = line.partition(":")
            meta[key.strip()] = _parse_value(raw)
    return meta, match.group(2)


def load_markdown(path: Path) -> Document:
    meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
    doc_id = str(meta.pop("doc_id", path.stem))
    title = str(meta.pop("title", "")) or _first_heading(body) or doc_id
    doc_type = str(meta.pop("doc_type", "markdown"))
    return Document(doc_id, title, doc_type, body.strip(), meta, str(path))


def load_pdf(path: Path) -> Document:
    """Extract the text of every page, separated by blank lines."""
    from pypdf import PdfReader

    reader = PdfReader(path)
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    info_title = reader.metadata.title if reader.metadata else None
    body = "\n\n".join(p for p in pages if p)
    meta: dict[str, Any] = {"pages": len(reader.pages)}
    return Document(path.stem, info_title or path.stem, "pdf", body, meta, str(path))


def load_dir(directory: Path) -> Iterator[Document]:
    """Every ``.md`` and ``.pdf`` file in a folder, in name order."""
    for path in sorted(directory.iterdir()):
        suffix = path.suffix.lower()
        if suffix == ".md":
            yield load_markdown(path)
        elif suffix == ".pdf":
            yield load_pdf(path)


def _first_heading(body: str) -> str:
    for line in body.splitlines():
        if line.startswith("#"):
            return line.lstrip("#").strip()
    return ""
