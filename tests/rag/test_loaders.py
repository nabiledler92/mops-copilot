from __future__ import annotations

import json
from pathlib import Path

from mops_copilot.rag.loaders import load_dir, load_markdown, load_pdf, parse_front_matter
from mops_copilot.rag.models import Document


def test_front_matter_is_split_from_the_body() -> None:
    meta, body = parse_front_matter("---\ndoc_id: x1\ncampaign_ids: [C01, C02]\n---\n\n# T\n")
    assert meta == {"doc_id": "x1", "campaign_ids": ["C01", "C02"]}
    assert body.strip() == "# T"


def test_windows_line_endings_are_handled(tmp_path: Path) -> None:
    p = tmp_path / "w.md"
    p.write_bytes(b"---\r\ndoc_id: win\r\ntitle: Win\r\n---\r\n\r\nBody line\r\n")
    doc = load_markdown(p)
    assert (doc.doc_id, doc.title, doc.body) == ("win", "Win", "Body line")


def test_markdown_without_front_matter_falls_back_to_file_name(tmp_path: Path) -> None:
    p = tmp_path / "notes.md"
    p.write_text("# Some notes\n\nText.\n", encoding="utf-8")
    doc = load_markdown(p)
    assert (doc.doc_id, doc.title, doc.doc_type) == ("notes", "Some notes", "markdown")


def test_synthetic_corpus_loads(corpus: list[Document]) -> None:
    assert len(corpus) == 25
    ids = {d.doc_id for d in corpus}
    assert len(ids) == 25
    webinar = next(d for d in corpus if d.doc_id == "pb_webinar")
    assert webinar.doc_type == "playbook"
    assert webinar.title == "Webinar playbook"
    assert webinar.metadata["campaign_ids"] == ["C06", "C07"]
    assert webinar.body.startswith("# Webinar playbook")


def test_every_doc_cited_by_the_eval_set_exists(corpus: list[Document]) -> None:
    ids = {d.doc_id for d in corpus}
    evals = Path(__file__).parents[2] / "evals" / "eval_v0.jsonl"
    for line in evals.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        docs = {s for s in item["source_ids"] if not s.startswith("table:")}
        assert docs <= ids, item["id"]


def _tiny_pdf(text: str) -> bytes:
    """A one-page PDF with one line of Helvetica text, built by hand."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


def test_pdf_text_is_extracted(tmp_path: Path) -> None:
    p = tmp_path / "launch_review.pdf"
    p.write_bytes(_tiny_pdf("Launch review: CPL fell to 92 dollars"))
    doc = load_pdf(p)
    assert doc.doc_id == "launch_review"
    assert doc.doc_type == "pdf"
    assert "CPL fell to 92 dollars" in doc.body
    assert [d.doc_id for d in load_dir(tmp_path)] == ["launch_review"]
