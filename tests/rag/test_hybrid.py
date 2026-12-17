"""Acceptance tests for YOUR hybrid search (src/mops_copilot/rag/retriever.py).

Marked xfail while the functions raise NotImplementedError; delete ``pytestmark``
once they pass. A test that fails for any other reason fails for real.
"""

from __future__ import annotations

import psycopg
import pytest

from mops_copilot.rag import store
from mops_copilot.rag.embed import HashEmbedder
from mops_copilot.rag.models import Chunk, Hit
from mops_copilot.rag.retriever import PgRetriever, reciprocal_rank_fusion

pytestmark = pytest.mark.xfail(raises=NotImplementedError, strict=False)


# reciprocal_rank_fusion: pure Python, no database.


def ids(fused: list[tuple[str, float]]) -> list[str]:
    return [cid for cid, _ in fused]


def test_one_ranking_keeps_its_order() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"]])
    assert ids(fused) == ["a", "b", "c"]
    assert [s for _, s in fused] == pytest.approx([1 / 61, 1 / 62, 1 / 63])


def test_found_by_both_beats_top_of_one() -> None:
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "c"]]))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert ids(reciprocal_rank_fusion([["a", "b"], ["b", "c"]])) == ["b", "a", "c"]


def test_equal_scores_are_ordered_by_chunk_id() -> None:
    assert ids(reciprocal_rank_fusion([["y", "x"], ["x", "y"]])) == ["x", "y"]


def test_repeat_inside_one_ranking_counts_once_at_best_position() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "a"]])
    assert ids(fused) == ["a", "b"]
    assert dict(fused) == pytest.approx({"a": 1 / 61, "b": 1 / 62})


def test_k_sets_the_damping() -> None:
    assert dict(reciprocal_rank_fusion([["a", "b"]], k=0)) == pytest.approx({"a": 1.0, "b": 0.5})


@pytest.mark.parametrize("rankings", [[], [[]], [[], []]])
def test_nothing_to_fuse(rankings: list[list[str]]) -> None:
    assert reciprocal_rank_fusion(rankings) == []


def test_negative_k_is_rejected() -> None:
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=-1)


# keyword_search: Postgres full-text search.

TEXTS = {
    "pb_metrics_glossary#000": "ROAS (return on ad spend) is won deal value divided by spend.",
    "pb_webinar#000": "Send three webinar reminder emails: a day before and an hour before.",
    "pm_meta_test#000": "The Meta lookalike test was stopped early because CPL was too high.",
    "brief_c09#000": "Brightlane partner co-marketing, paid as a fixed sponsorship fee.",
    "brief_c09#001": "Brightlane partner co-marketing, paid as a fixed sponsorship fee.",
}


def _store(db: psycopg.Connection, embedder: HashEmbedder) -> None:
    chunks = [Chunk(cid, cid.split("#")[0], int(cid[-3:]), t) for cid, t in TEXTS.items()]
    vectors = embedder.embed_documents([c.text for c in chunks])
    store.replace_chunks(db, embedder.name, chunks, vectors)
    # Same ids under another model name: these must never be returned.
    store.replace_chunks(db, "pytest-other", chunks, vectors)


def found(hits: list[Hit]) -> list[str]:
    return [h.chunk.chunk_id for h in hits]


def test_keyword_finds_an_exact_term(db: psycopg.Connection, embedder: HashEmbedder) -> None:
    _store(db, embedder)
    hits = PgRetriever(db, embedder).keyword_search("How is ROAS calculated?", k=10)
    assert found(hits) == ["pb_metrics_glossary#000"]


def test_keyword_matches_any_word_not_all(db: psycopg.Connection, embedder: HashEmbedder) -> None:
    _store(db, embedder)
    hits = PgRetriever(db, embedder).keyword_search("Brightlane webinar", k=10)
    assert set(found(hits)) == {"brief_c09#000", "brief_c09#001", "pb_webinar#000"}


def test_keyword_stems_words(db: psycopg.Connection, embedder: HashEmbedder) -> None:
    _store(db, embedder)
    hits = PgRetriever(db, embedder).keyword_search("reminders", k=10)
    assert found(hits) == ["pb_webinar#000"]


def test_keyword_ignores_stop_words(db: psycopg.Connection, embedder: HashEmbedder) -> None:
    _store(db, embedder)
    assert PgRetriever(db, embedder).keyword_search("what is the", k=10) == []


def test_keyword_ties_are_ordered_by_chunk_id(
    db: psycopg.Connection, embedder: HashEmbedder
) -> None:
    _store(db, embedder)
    hits = PgRetriever(db, embedder).keyword_search("Brightlane sponsorship", k=10)
    assert found(hits) == ["brief_c09#000", "brief_c09#001"]


def test_keyword_respects_k(db: psycopg.Connection, embedder: HashEmbedder) -> None:
    _store(db, embedder)
    assert len(PgRetriever(db, embedder).keyword_search("Brightlane webinar", k=2)) == 2


def test_keyword_score_is_cosine(db: psycopg.Connection, embedder: HashEmbedder) -> None:
    _store(db, embedder)
    retriever = PgRetriever(db, embedder)
    query = "Brightlane sponsorship"
    by_vector = {h.chunk.chunk_id: h.score for h in retriever.search(query, k=10)}
    for h in retriever.keyword_search(query, k=10):
        assert h.score == pytest.approx(by_vector[h.chunk.chunk_id], abs=1e-5)


def test_keyword_non_positive_k_skips_the_database(embedder: HashEmbedder) -> None:
    class NoDb:
        def __getattr__(self, name: str) -> object:
            raise AssertionError("the database should not be queried")

    retriever = PgRetriever(NoDb(), embedder)  # type: ignore[arg-type]
    assert retriever.keyword_search("anything", k=0) == []


# hybrid_search: fusion of the two searches. Fake searches, no database.


def hit(cid: str, score: float) -> Hit:
    return Hit(Chunk(cid, cid.split("#")[0], 0, cid), score)


class FakeRetriever(PgRetriever):
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int]] = []

    def search(self, query: str, k: int) -> list[Hit]:
        self.calls.append(("vector", query, k))
        return [hit("a#000", 0.9), hit("b#000", 0.8), hit("c#000", 0.7)][:k]

    def keyword_search(self, query: str, k: int) -> list[Hit]:
        self.calls.append(("keyword", query, k))
        return [hit("c#000", 0.7), hit("d#000", 0.2)][:k]


def test_hybrid_fuses_both_rankings() -> None:
    hits = FakeRetriever().hybrid_search("q", k=4)
    # c: 1/63 + 1/61, a: 1/61, b: 1/62, d: 1/62 (b before d by chunk_id)
    assert found(hits) == ["c#000", "a#000", "b#000", "d#000"]


def test_hybrid_keeps_cosine_scores_and_respects_k() -> None:
    hits = FakeRetriever().hybrid_search("q", k=2)
    assert [(h.chunk.chunk_id, h.score) for h in hits] == [("c#000", 0.7), ("a#000", 0.9)]


def test_hybrid_asks_both_searches_for_candidates() -> None:
    retriever = FakeRetriever()
    retriever.hybrid_search("q", k=2, candidates=7)
    assert sorted(retriever.calls) == [("keyword", "q", 7), ("vector", "q", 7)]


def test_hybrid_non_positive_k_skips_searching() -> None:
    retriever = FakeRetriever()
    assert retriever.hybrid_search("q", k=0) == []
    assert retriever.calls == []
