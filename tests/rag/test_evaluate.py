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


@pytest.mark.parametrize(
    ("answer", "value"),
    [
        ("CPL was $316 per lead against a $150 target.", 316.09),  # rounded in the answer
        ("Blended CPL was $94.", 93.65),
        ("$3,547,500 from 99 won deals.", 3547500.0),
        ("About $3.5 million in won deals.", 3547500.0),
        ("A fixed $12,000 fee.", 12000),
        ("A fixed $12k fee.", 12000),
        ("Attendance was 27.3%.", 27.3),
        ("ROAS was about 3.15x.", 3.15),
        ("Priya Shah owns the most won value.", "Priya Shah"),
        ("LinkedIn brought the most leads.", "linkedin"),
        ("They paused it on 6 October.", "2026-10-06"),
        ("They paused it on October 6, 2026.", "2026-10-06"),
    ],
)
def test_fact_found(answer: str, value: object) -> None:
    assert ev.fact_found(answer, value)


@pytest.mark.parametrize(
    ("answer", "value"),
    [
        ("The stop rule was $225.", 220),  # a different number is not a match
        ("Attendance was 27.5%.", 27.3),  # 27.5 is not 27.3 at one decimal
        ("Campaign C01 ran in April.", 1),  # IDs are not numbers
        ("$3.5 million in won deals.", 2056000.0),
        ("Chloe Bennett owns it.", "Priya Shah"),
        ("They paused it on 16 October.", "2026-10-06"),
    ],
)
def test_fact_not_found(answer: str, value: object) -> None:
    assert not ev.fact_found(answer, value)


def test_facts_recall_scores_the_share_of_facts_found() -> None:
    ref = {"facts": {"cpl_usd": 316.09, "target_cpl_usd": 150}}
    out = {"answer": "It ran at $316 per lead [pm_meta_test]."}
    result = ev.facts_recall(out, ref)
    assert result["key"] == "facts_recall"
    assert result["score"] == 0.5
    assert "target_cpl_usd" in result["comment"]


def test_facts_recall_skips_questions_without_facts() -> None:
    assert ev.facts_recall({"answer": "Within one business day."}, {"facts": {}}) == {"results": []}


IDK_REF = {"answer": "I don't know based on the available documents.", "source_ids": []}


@pytest.mark.parametrize(
    ("abstained", "ref", "score", "comment"),
    [
        (True, IDK_REF, 1, "abstained correctly"),
        (False, IDK_REF, 0, "answered when it should abstain"),
        (False, {"answer": "Within one business day."}, 1, "answered correctly"),
        (True, {"answer": "Within one business day."}, 0, "abstained wrongly"),
    ],
)
def test_abstention(abstained: bool, ref: dict[str, object], score: int, comment: str) -> None:
    result = ev.abstention({"abstained": abstained}, ref)
    assert result == {"key": "abstention", "score": score, "comment": comment}


@pytest.mark.parametrize(
    "evaluator", [ev.retrieval_hit, ev.retrieval_recall, ev.citation_hit, ev.citation_precision]
)
def test_source_scores_skip_questions_without_sources(evaluator: ev.Evaluator) -> None:
    out = _out(["brief_c05"], ["brief_c05"])
    assert evaluator(out, IDK_REF) == {"results": []}
