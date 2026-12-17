from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest

from mops_copilot.rag import store
from mops_copilot.rag.embed import HashEmbedder
from mops_copilot.rag.loaders import load_dir
from mops_copilot.rag.models import Document
from mops_copilot.synth.docs import build_docs
from mops_copilot.synth.world import generate


@pytest.fixture(scope="session")
def docs_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The 25 synthetic docs from seed 42, written as markdown like `mops-data generate`."""
    out = tmp_path_factory.mktemp("docs")
    for d in build_docs(generate(42)):
        (out / f"{d.doc_id}.md").write_text(d.markdown(), encoding="utf-8")
    return out


@pytest.fixture(scope="session")
def corpus(docs_dir: Path) -> list[Document]:
    return list(load_dir(docs_dir))


class PytestEmbedder(HashEmbedder):
    """A hash embedder under its own model name, so test rows never mix with real ones."""

    @property
    def name(self) -> str:
        return "pytest-hash"


@pytest.fixture
def embedder() -> PytestEmbedder:
    return PytestEmbedder()


@pytest.fixture
def db() -> Iterator[psycopg.Connection]:
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("needs TEST_DATABASE_URL")
    conn = store.connect(url)
    store.ensure_schema(conn)
    yield conn
    conn.rollback()
    conn.execute("delete from mops.doc_chunks where embedding_model like 'pytest%'")
    conn.commit()
    conn.close()
