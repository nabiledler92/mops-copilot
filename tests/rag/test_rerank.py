from __future__ import annotations

from collections.abc import Sequence

import pytest

from mops_copilot.rag.models import Chunk, Hit
from mops_copilot.rag.rerank import (
    OverlapReranker,
    make_reranker,
    passage,
    rerank,
    reranking,
)


def hit(chunk_id: str, text: str, score: float = 0.5, title: str = "") -> Hit:
    doc_id = chunk_id.split("#")[0]
    return Hit(Chunk(chunk_id=chunk_id, doc_id=doc_id, index=0, text=text, title=title), score)


class FixedReranker:
    """Scores each passage by a lookup on a word it contains, and records its calls."""

    def __init__(self, by_word: dict[str, float]) -> None:
        self.by_word = by_word
        self.calls: list[tuple[str, list[str]]] = []

    @property
    def name(self) -> str:
        return "fixed"

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.calls.append((query, list(passages)))
        return [max((s for w, s in self.by_word.items() if w in p), default=0.0) for p in passages]


HITS = [
    hit("a#000", "alpha", 0.9),
    hit("b#000", "bravo", 0.8),
    hit("c#000", "charlie", 0.7),
    hit("d#000", "delta", 0.6),
]


def ids(hits: list[Hit]) -> list[str]:
    return [h.chunk.chunk_id for h in hits]


def test_rerank_orders_by_reranker_score_and_keeps_k() -> None:
    r = FixedReranker({"charlie": 3.0, "alpha": 2.0, "delta": 1.0})
    assert ids(rerank("q", HITS, r, 2)) == ["c#000", "a#000"]


def test_rerank_keeps_the_cosine_scores() -> None:
    r = FixedReranker({"delta": 9.0})
    top = rerank("q", HITS, r, 1)
    assert top == [HITS[3]]
    assert top[0].score == 0.6


def test_rerank_ties_are_ordered_by_chunk_id() -> None:
    hits = [hit("z#000", "same"), hit("m#000", "same"), hit("b#000", "same")]
    assert ids(rerank("q", hits, FixedReranker({}), 3)) == ["b#000", "m#000", "z#000"]


@pytest.mark.parametrize("k", [0, -1])
def test_rerank_non_positive_k_skips_the_model(k: int) -> None:
    r = FixedReranker({})
    assert rerank("q", HITS, r, k) == []
    assert r.calls == []


def test_rerank_nothing_to_rerank() -> None:
    r = FixedReranker({})
    assert rerank("q", [], r, 5) == []
    assert r.calls == []


def test_rerank_rejects_a_wrong_number_of_scores() -> None:
    class Broken(FixedReranker):
        def score(self, query: str, passages: Sequence[str]) -> list[float]:
            return [1.0]

    with pytest.raises(ValueError):
        rerank("q", HITS, Broken({}), 2)


def test_reranker_reads_title_section_and_text() -> None:
    c = Chunk(
        chunk_id="x#000",
        doc_id="x",
        index=0,
        text="CPL was $121.",
        title="Brightlane",
        section="Results",
    )
    assert passage(c) == "Brightlane / Results\n\nCPL was $121."
    assert passage(Chunk(chunk_id="y#000", doc_id="y", index=0, text="plain")) == "plain"


def test_reranking_fetches_a_shortlist_and_keeps_k() -> None:
    asked: list[int] = []

    def retrieve(query: str, k: int) -> list[Hit]:
        asked.append(k)
        return HITS[:k]

    r = FixedReranker({"delta": 5.0, "bravo": 4.0})
    top = reranking(retrieve, r, candidates=20)("q", 2)
    assert asked == [20]
    assert ids(top) == ["d#000", "b#000"]
    assert r.calls[0][0] == "q"


def test_reranking_asks_for_k_when_k_is_above_candidates() -> None:
    asked: list[int] = []

    def retrieve(query: str, k: int) -> list[Hit]:
        asked.append(k)
        return HITS

    reranking(retrieve, FixedReranker({}), candidates=3)("q", 4)
    assert asked == [4]


def test_reranking_non_positive_k_skips_retrieval() -> None:
    def retrieve(query: str, k: int) -> list[Hit]:
        raise AssertionError("should not search")

    assert reranking(retrieve, FixedReranker({}))("q", 0) == []


def test_overlap_reranker_prefers_passages_with_the_question_words() -> None:
    r = OverlapReranker()
    near, far = r.score(
        "Did the Brightlane partnership beat its target CPL?",
        ["Brightlane partnership results: CPL $121 against a $175 target.", "Meta CPL was $316."],
    )
    assert near > far
    assert r.score("is it", ["anything"]) == [0.0]
    assert r.score("question", []) == []


def test_make_reranker() -> None:
    assert make_reranker("overlap").name == "overlap"
    with pytest.raises(ValueError):
        make_reranker("nope")
