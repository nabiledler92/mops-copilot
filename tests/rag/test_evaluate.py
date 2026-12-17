from __future__ import annotations

from mops_copilot.rag import evaluate as ev

REF = {"source_ids": ["pm_meta_test", "brief_c05"]}


def _out(hits: list[str], cited: list[str], abstained: bool = False) -> dict[str, object]:
    return {"hits": [{"doc_id": d} for d in hits], "citations": cited, "abstained": abstained}


def test_retrieval_scores() -> None:
    out = _out(["brief_c05", "brief_c05", "pb_outreach"], [])
    assert ev.retrieval_hit(out, REF)["score"] == 1
    assert ev.retrieval_recall(out, REF)["score"] == 0.5
    assert ev.retrieval_hit(_out(["pb_outreach"], []), REF)["score"] == 0


def test_citation_scores() -> None:
    out = _out([], ["pm_meta_test", "pb_outreach"])
    assert ev.citation_hit(out, REF)["score"] == 1
    assert ev.citation_precision(out, REF)["score"] == 0.5
    assert ev.citation_precision(_out([], []), REF)["score"] == 0.0


def test_answered() -> None:
    assert ev.answered(_out([], [], abstained=True))["score"] == 0
    assert ev.answered(_out([], []))["score"] == 1
