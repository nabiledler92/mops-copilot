from __future__ import annotations

from typing import Any

import pytest

from mops_copilot.rag import judges as j

HITS = [{"doc_id": "brief_c05", "title": "Brief C05", "text": "Budget is $12,000."}]
QUESTION = {"question": "What is the C05 budget?"}
REFERENCE = {"answer": "The C05 budget is $12,000.", "source_ids": ["brief_c05"]}


class FakeJudge:
    """Records each call and returns a canned reply."""

    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def __call__(self, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((system, prompt, schema))
        return self.reply


@pytest.mark.parametrize(
    ("verdict", "score"), [("correct", 1.0), ("partially_correct", 0.5), ("incorrect", 0.0)]
)
def test_correctness_maps_verdict_to_score(verdict: str, score: float) -> None:
    judge = FakeJudge({"reasoning": "Matches.", "verdict": verdict})
    out = {"answer": "It is $12k [brief_c05].", "hits": HITS}
    result = j.make_correctness(judge)(QUESTION, out, REFERENCE)
    assert result == {"key": "correctness", "score": score, "comment": f"{verdict}: Matches."}


def test_correctness_sends_question_reference_and_answer() -> None:
    judge = FakeJudge({"reasoning": "ok", "verdict": "correct"})
    j.make_correctness(judge)(QUESTION, {"answer": "It is $12k."}, REFERENCE)
    system, prompt, schema = judge.calls[0]
    assert system == j.CORRECTNESS_SYSTEM
    assert schema == j.CORRECTNESS_SCHEMA
    assert "<question>\nWhat is the C05 budget?\n</question>" in prompt
    assert "<reference>\nThe C05 budget is $12,000.\n</reference>" in prompt
    assert "<answer>\nIt is $12k.\n</answer>" in prompt


def test_groundedness_scores_share_of_supported_claims() -> None:
    judge = FakeJudge(
        {
            "claims": [
                {"claim": "Budget is $12k", "supported": True},
                {"claim": "It ran in Q3", "supported": False},
            ]
        }
    )
    out = {"answer": "Budget is $12k and it ran in Q3.", "hits": HITS, "abstained": False}
    result = j.make_groundedness(judge)(out)
    assert result["key"] == "groundedness"
    assert result["score"] == 0.5
    assert result["comment"] == "unsupported: It ran in Q3"
    _, prompt, schema = judge.calls[0]
    assert schema == j.GROUNDEDNESS_SCHEMA
    assert 'doc_id="brief_c05"' in prompt and "Budget is $12,000." in prompt


def test_groundedness_all_supported_comment() -> None:
    judge = FakeJudge({"claims": [{"claim": "Budget is $12k", "supported": True}]})
    result = j.make_groundedness(judge)({"answer": "Budget is $12k.", "hits": HITS})
    assert result["score"] == 1.0
    assert result["comment"] == "all 1 claims supported"


@pytest.mark.parametrize(
    "out",
    [
        {
            "answer": "I don't know based on the available documents.",
            "hits": HITS,
            "abstained": True,
        },
        {"answer": "Something.", "hits": []},
    ],
)
def test_groundedness_gives_no_score_without_claims_to_check(out: dict[str, Any]) -> None:
    judge = FakeJudge({"claims": []})
    assert j.make_groundedness(judge)(out) == {"results": []}
    assert judge.calls == []  # no model call wasted


def test_groundedness_gives_no_score_when_judge_finds_no_claims() -> None:
    judge = FakeJudge({"claims": []})
    assert j.make_groundedness(judge)({"answer": "See the brief.", "hits": HITS}) == {"results": []}


def test_schemas_are_strict() -> None:
    for schema in (j.CORRECTNESS_SCHEMA, j.GROUNDEDNESS_SCHEMA):
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
    assert set(j.CORRECTNESS_SCHEMA["properties"]["verdict"]["enum"]) == set(j.VERDICT_SCORE)


def test_judge_evaluators_are_named_for_langsmith() -> None:
    names = [e.__name__ for e in j.make_judge_evaluators(FakeJudge({}))]
    assert names == ["correctness", "groundedness"]
