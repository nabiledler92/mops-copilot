from __future__ import annotations

import math

import pytest

from mops_copilot.rag.embed import HashEmbedder, make_embedder


def _cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_hash_embedder_is_deterministic_and_normalised() -> None:
    e = HashEmbedder(dim=64)
    v = e.embed_query("webinar reminder emails")
    assert v == e.embed_documents(["webinar reminder emails"])[0]
    assert len(v) == 64
    assert math.isclose(sum(x * x for x in v), 1.0)
    assert e.embed_query("") == [0.0] * 64


def test_hash_embedder_ranks_shared_words_higher() -> None:
    e = HashEmbedder()
    q = e.embed_query("How many webinar reminder emails?")
    near, far = e.embed_documents(["Send three webinar reminder emails.", "Meta CPL was $316."])
    assert _cos(q, near) > _cos(q, far)


def test_unknown_embedder_kind() -> None:
    with pytest.raises(ValueError):
        make_embedder("nope")
