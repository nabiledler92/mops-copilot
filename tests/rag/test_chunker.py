"""Acceptance tests for YOUR chunker (src/mops_copilot/rag/chunker.py).

They are marked xfail while chunk_document raises NotImplementedError. Once you
write it, a failing assertion fails the build. When they all pass, delete the
`todo` marker below.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import pytest

from mops_copilot.rag.chunker import chunk_document
from mops_copilot.rag.models import Document


def doc(body: str, doc_id: str = "d1") -> Document:
    return Document(doc_id, "Title", "playbook", body)


def words(prefix: str, n: int) -> str:
    """Unique tokens such as a0001 a0002 ..., so we can check nothing goes missing."""
    return " ".join(f"{prefix}{i:04d}" for i in range(n))


# 1, 2: empty input and bad arguments


@pytest.mark.parametrize("body", ["", "   \n\n  "])
def test_empty_body_gives_no_chunks(body: str) -> None:
    assert chunk_document(doc(body)) == []


@pytest.mark.parametrize(("max_chars", "overlap"), [(100, -1), (100, 100), (100, 150)])
def test_bad_overlap_is_rejected(max_chars: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_document(doc("text"), max_chars=max_chars, overlap=overlap)


# 3, 4: size limits


def test_short_body_is_one_chunk() -> None:
    chunks = chunk_document(doc("\n  # Heading\n\nA short body.  \n"), max_chars=500)
    assert [c.text for c in chunks] == ["# Heading\n\nA short body."]


@pytest.mark.parametrize("max_chars", [200, 400, 1200])
def test_no_chunk_is_too_long_or_blank(corpus: list[Document], max_chars: int) -> None:
    for d in corpus:
        chunks = chunk_document(d, max_chars=max_chars, overlap=max_chars // 8)
        assert chunks, d.doc_id
        for c in chunks:
            assert 0 < len(c.text) <= max_chars, c.chunk_id
            assert c.text.strip(), c.chunk_id


# 5: headings


def test_sections_that_fit_are_never_cut() -> None:
    sections = [f"## Part {n}\n\n{words(n.lower(), 35)}" for n in "ABCD"]  # ~210 chars each
    body = "# Title\n\nIntro line.\n\n" + "\n\n".join(sections)
    chunks = chunk_document(doc(body), max_chars=450, overlap=40)
    for s in sections:
        assert any(s in c.text for c in chunks), s[:12]


# 6: paragraphs, then lines, then mid-line


def test_long_section_splits_between_paragraphs() -> None:
    paragraphs = [words(f"p{i}x", 25) for i in range(12)]  # ~150 chars each
    chunks = chunk_document(doc("\n\n".join(paragraphs)), max_chars=500, overlap=50)
    assert len(chunks) > 1
    for p in paragraphs:
        assert any(p in c.text for c in chunks), p[:10]


def test_long_paragraph_splits_between_lines() -> None:
    lines = [words(f"l{i}x", 12) for i in range(30)]  # ~72 chars each, one paragraph
    chunks = chunk_document(doc("\n".join(lines)), max_chars=300, overlap=30)
    for line in lines:
        assert any(line in c.text for c in chunks), line[:10]


def test_one_huge_line_is_cut_with_overlap() -> None:
    body = words("w", 600)  # one line of ~3000 characters
    max_chars, overlap = 500, 100
    chunks = chunk_document(doc(body), max_chars=max_chars, overlap=overlap)
    assert len(chunks) >= 6
    tokens = body.split()
    joined = [set(c.text.split()) for c in chunks]
    for t in tokens:  # 7: a token cut at a boundary appears whole in the next chunk
        assert any(t in s for s in joined), t
    for prev, nxt in itertools.pairwise(chunks):
        tail = prev.text[-(overlap // 2) :].strip()
        assert tail in nxt.text, (prev.chunk_id, nxt.chunk_id)


def test_paragraph_split_repeats_the_overlap() -> None:
    paragraphs = [words(f"p{i}x", 18) for i in range(6)]  # ~108 chars each
    max_chars, overlap = 200, 40
    chunks = chunk_document(doc("# Big\n" + "\n\n".join(paragraphs)), max_chars, overlap)
    assert len(chunks) > 1
    for prev, nxt in itertools.pairwise(chunks):  # 7: same check as the huge-line test
        tail = prev.text[-(overlap // 2) :].strip()
        assert tail in nxt.text, (prev.chunk_id, nxt.chunk_id)


# 8: ids and metadata


def test_ids_and_metadata() -> None:
    body = words("intro", 30) + "\n\n## Results\n\n" + words("res", 60)
    d = Document("pm_x", "Post-mortem X", "post_mortem", body)
    chunks = chunk_document(d, max_chars=250, overlap=30)
    assert [c.chunk_id for c in chunks] == [f"pm_x#{i:03d}" for i in range(len(chunks))]
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert {(c.doc_id, c.title, c.doc_type) for c in chunks} == {
        ("pm_x", "Post-mortem X", "post_mortem")
    }
    assert chunks[0].section is None
    assert chunks[-1].section == "Results"


def test_short_doc_with_intro_before_heading_has_no_section() -> None:
    chunks = chunk_document(doc("Intro line.\n\n# Setup\nSteps here."), max_chars=200)
    assert chunks[0].section is None


def test_real_docs_get_their_heading_as_section(corpus: list[Document]) -> None:
    d = next(x for x in corpus if x.doc_id == "pb_webinar")
    assert chunk_document(d)[0].section == "Webinar playbook"


# 9: deterministic


def test_same_input_same_output(corpus: list[Document]) -> None:
    for d in corpus[:5]:
        assert chunk_document(d, 300, 40) == chunk_document(d, 300, 40)


def test_chunk_ids_are_unique_across_the_corpus(corpus: list[Document]) -> None:
    ids = [c.chunk_id for d in corpus for c in chunk_document(d)]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"[a-z0-9_]+#\d{3}", i) for i in ids)


def test_default_size_splits_the_metrics_glossary(tmp_path: Path) -> None:
    """At the default size each metric definition is not buried in one big glossary chunk
    (the 1200-character default lost the ROAS question in the Phase 3 eval)."""
    from mops_copilot.rag.loaders import load_markdown
    from mops_copilot.synth.docs import build_docs
    from mops_copilot.synth.world import generate

    glossary = next(d for d in build_docs(generate(42)) if d.doc_id == "pb_metrics_glossary")
    path = tmp_path / "pb_metrics_glossary.md"
    path.write_text(glossary.markdown(), encoding="utf-8")
    chunks = chunk_document(load_markdown(path))
    assert len(chunks) >= 3
    assert all(len(c.text) <= 600 for c in chunks)
