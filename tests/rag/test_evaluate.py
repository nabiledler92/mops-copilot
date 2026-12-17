from __future__ import annotations

from types import SimpleNamespace

import pytest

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


def test_format_scores_puts_experiments_side_by_side() -> None:
    table: ev.ScoreTable = {
        "rag-v1": {"citation_precision": 0.5714, "answered": 1.0},
        "rag-v2": {"citation_precision": 1.0},
    }
    lines = ev.format_scores(table).splitlines()
    assert lines[0].split() == ["rag-v1", "rag-v2"]
    assert lines[1].split() == ["answered", "1.00", "-"]
    assert lines[2].split() == ["citation_precision", "0.57", "1.00"]


def test_format_scores_without_scores_says_so() -> None:
    assert "No scores yet" in ev.format_scores({"rag-v1": {}})


def test_experiment_scores_reads_project_stats(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, object]] = []

    stats = {"answered": {"n": 14, "avg": 1.0}, "citation_hit": {"n": 14, "avg": 0.5}}

    class FakeClient:
        def read_project(self, **kwargs: object) -> SimpleNamespace:
            calls.append(kwargs)
            return SimpleNamespace(feedback_stats=stats)

    monkeypatch.setattr("langsmith.Client", FakeClient)
    assert ev.experiment_scores(["rag-v1"]) == {"rag-v1": {"answered": 1.0, "citation_hit": 0.5}}
    assert calls == [{"project_name": "rag-v1", "include_stats": True}]
