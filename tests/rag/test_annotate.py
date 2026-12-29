from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from mops_copilot.rag.annotate import (
    HUMAN_KEY,
    RunRow,
    agreement,
    create_queue,
    fetch_rows,
    format_agreement,
    select_for_review,
    to_row,
    window_start,
)


def row(i: int, judge: float | None, human: float | None = None) -> RunRow:
    return RunRow(f"run-{i:02d}", None, f"question {i}", judge, human)


ROWS = [row(i, 1.0) for i in range(20)] + [row(20, 0.5), row(21, 0.0), row(22, None)]


def ids(rows: list[RunRow]) -> list[str]:
    return [r.run_id for r in rows]


def test_review_takes_every_doubtful_answer_then_a_sample() -> None:
    picked = select_for_review(ROWS, 6)
    assert len(picked) == 6
    assert {"run-20", "run-21"} <= set(ids(picked))
    assert "run-22" not in ids(picked)  # no judge score
    assert ids(picked) == sorted(ids(picked))


def test_review_sample_is_the_same_every_time() -> None:
    assert ids(select_for_review(ROWS, 8)) == ids(select_for_review(list(reversed(ROWS)), 8))


def test_review_caps_at_n_and_at_what_there_is() -> None:
    assert len(select_for_review(ROWS, 1)) == 1
    assert ids(select_for_review(ROWS, 1)) == ["run-20"]
    assert len(select_for_review(ROWS, 100)) == 22
    assert select_for_review(ROWS, 0) == []


def test_to_row_reads_scores_from_dicts_or_objects() -> None:
    run = SimpleNamespace(
        id="abc",
        start_time=datetime(2026, 12, 18, tzinfo=UTC),
        inputs={"question": "Why?"},
        feedback_stats={
            "correctness": SimpleNamespace(avg=0.5),
            HUMAN_KEY: {"avg": 1.0},
        },
    )
    r = to_row(run)
    assert (r.run_id, r.question, r.judge, r.human) == ("abc", "Why?", 0.5, 1.0)
    bare = to_row(SimpleNamespace(id="x", start_time=None, inputs=None, feedback_stats=None))
    assert (bare.judge, bare.human, bare.question) == (None, None, "")


def test_agreement() -> None:
    rows = [row(1, 1.0, 1.0), row(2, 0.5, 1.0), row(3, 0.0, 0.0), row(4, 1.0, 0.5), row(5, 1.0)]
    a = agreement(rows)
    assert a.graded == 4
    assert a.exact == 0.5
    assert a.pass_fail == 0.5  # run 2 and run 4 cross the "fully correct" line
    assert a.mean_abs_diff == pytest.approx(0.25)
    assert ids(a.disagreements) == ["run-02", "run-04"]
    text = format_agreement(a)
    assert "exact agreement:        0.50" in text
    assert "1.0 vs 0.5  question 2" in text


def test_agreement_with_nothing_graded() -> None:
    a = agreement([row(1, 1.0)])
    assert a.graded == 0
    assert "Grade some first" in format_agreement(a)


class FakeClient:
    """Stands in for ``langsmith.Client``, recording the calls the queue makes."""

    def __init__(self, runs: list[Any], configs: list[Any] | None = None) -> None:
        self._runs = runs
        self._configs = configs or []
        self.calls: list[tuple[str, Any]] = []
        self.runs = SimpleNamespace(query=self._query)
        self.annotation_queues = SimpleNamespace(items=SimpleNamespace(create=self._add))

    def read_project(self, *, project_name: str) -> Any:
        self.calls.append(("read_project", project_name))
        return SimpleNamespace(id="proj-1", start_time=datetime(2026, 12, 18, 7, 0))

    async def _iterate(self) -> AsyncIterator[Any]:
        for run in self._runs:
            yield run

    def _query(self, **kwargs: Any) -> AsyncIterator[Any]:
        self.calls.append(("query", kwargs))
        return self._iterate()

    def list_feedback_configs(self, *, feedback_key: list[str]) -> list[Any]:
        return self._configs

    def create_feedback_config(self, key: str, *, feedback_config: dict[str, Any]) -> None:
        self.calls.append(("create_feedback_config", (key, feedback_config)))

    def create_annotation_queue(self, **kwargs: Any) -> Any:
        self.calls.append(("create_annotation_queue", kwargs))
        return SimpleNamespace(id="queue-1", name=kwargs["name"])

    async def _add(self, queue_id: str, *, items: list[dict[str, Any]]) -> None:
        self.calls.append(("add_items", (queue_id, items)))

    def call(self, name: str) -> Any:
        return next(arg for n, arg in self.calls if n == name)


def fake_run(i: int, judge: float) -> Any:
    return SimpleNamespace(
        id=f"run-{i:02d}",
        start_time=datetime(2026, 12, 18, 7, i, tzinfo=UTC),
        inputs={"question": f"q{i}"},
        feedback_stats={"correctness": {"avg": judge}},
    )


def test_fetch_rows_asks_for_root_runs_of_the_experiment() -> None:
    client = FakeClient([fake_run(1, 1.0)])
    rows = asyncio.run(fetch_rows(client, "rag-v4"))
    assert ids(rows) == ["run-01"]
    query = client.call("query")
    assert query["project_ids"] == ["proj-1"]
    assert query["is_root"] is True
    assert {"ID", "START_TIME", "INPUTS", "FEEDBACK_STATS"} <= set(query["selects"])
    # Without this, runs.query only looks back one day and an older experiment is empty.
    assert query["min_start_time"] == datetime(2026, 12, 18, 6, 59, tzinfo=UTC)


def test_window_start_without_a_project_start_time_looks_back_a_year() -> None:
    start = window_start(SimpleNamespace())
    assert timedelta(days=364) < datetime.now(UTC) - start < timedelta(days=366)


def test_create_queue_loads_the_sample_with_a_rubric() -> None:
    runs = [fake_run(i, 1.0) for i in range(10)] + [fake_run(10, 0.5)]
    client = FakeClient(runs)
    queue, rows = asyncio.run(create_queue(client, "rag-v4", n=4))
    assert queue.id == "queue-1"
    assert len(rows) == 4 and "run-10" in ids(rows)
    key, config = client.call("create_feedback_config")
    assert key == HUMAN_KEY
    assert config["type"] == "categorical"
    assert [c["value"] for c in config["categories"]] == [1.0, 0.5, 0.0]
    q = client.call("create_annotation_queue")
    assert q["rubric_items"][0]["feedback_key"] == HUMAN_KEY
    queue_id, items = client.call("add_items")
    assert queue_id == "queue-1"
    assert [i["run_id"] for i in items] == ids(rows)
    assert all(i["item_type"] == "RUN" and i["start_time"] for i in items)


def test_create_queue_keeps_an_existing_feedback_config() -> None:
    client = FakeClient([fake_run(1, 0.5)], configs=[object()])
    asyncio.run(create_queue(client, "rag-v4"))
    assert all(n != "create_feedback_config" for n, _ in client.calls)


def test_create_queue_needs_judged_runs() -> None:
    with pytest.raises(SystemExit):
        asyncio.run(create_queue(FakeClient([]), "rag-v4"))
