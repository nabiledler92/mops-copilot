"""Check the LLM judge against your own grades, with a LangSmith annotation queue.

1. ``mops-rag annotate <experiment>`` picks a dozen answers from an experiment (every
   one the judge scored below 1, plus a fixed random sample of the rest) and loads them
   into a LangSmith annotation queue with a three-level rubric.
2. You grade each one in LangSmith under the feedback key ``human_correctness``,
   using the same rubric the judge uses (``judges.CORRECTNESS_SYSTEM``).
3. ``mops-rag agreement <experiment>`` compares your grades with the judge's
   ``correctness`` scores on the same runs.

Uses only LangSmith calls that are not deprecated: ``client.runs.query`` and
``client.annotation_queues.items.create`` (both async on ``Client``) and the
annotation-queue and feedback-config methods.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

JUDGE_KEY = "correctness"
HUMAN_KEY = "human_correctness"
DEFAULT_SAMPLE = 12
SEED = 20261228

CATEGORIES = [
    {"value": 1.0, "label": "correct"},
    {"value": 0.5, "label": "partially correct"},
    {"value": 0.0, "label": "incorrect"},
]

RUBRIC = """Grade the copilot's answer against the reference answer, as the LLM judge does.

- correct (1): every key fact in the reference is there and nothing contradicts it.
  "I don't know based on the available documents" is correct when the reference
  says the documents don't answer the question.
- partially correct (0.5): some key facts are right but one is missing or wrong.
- incorrect (0): the main fact is wrong or missing, or it abstains when the
  documents do answer the question.

Ignore style, length and citations. Try to grade before you look at the judge's
correctness score on the run."""


@dataclass(frozen=True)
class RunRow:
    run_id: str
    start_time: datetime | None
    question: str
    judge: float | None
    human: float | None = None


def _avg(stats: Any, key: str) -> float | None:
    """The average score for ``key`` in a run's feedback stats (dicts or objects)."""
    if not stats:
        return None
    entry = stats.get(key) if isinstance(stats, dict) else getattr(stats, key, None)
    if entry is None:
        return None
    value = entry.get("avg") if isinstance(entry, dict) else getattr(entry, "avg", None)
    return float(value) if value is not None else None


def to_row(run: Any) -> RunRow:
    inputs = run.inputs or {}
    question = inputs.get("question") or inputs.get("inputs", {}).get("question", "")
    return RunRow(
        run_id=str(run.id),
        start_time=run.start_time,
        question=str(question),
        judge=_avg(run.feedback_stats, JUDGE_KEY),
        human=_avg(run.feedback_stats, HUMAN_KEY),
    )


def select_for_review(
    rows: Sequence[RunRow], n: int = DEFAULT_SAMPLE, seed: int = SEED
) -> list[RunRow]:
    """Every run the judge scored below 1, then a seeded random sample of the rest, up to ``n``.

    The judge's misses and partial credit are where disagreement is likeliest; the
    random part checks that its full marks hold up too. Runs with no judge score are
    left out. The result is in run ID order, so it is the same on every call.
    """
    if n <= 0:
        return []
    scored = sorted((r for r in rows if r.judge is not None), key=lambda r: r.run_id)
    doubtful = [r for r in scored if r.judge is not None and r.judge < 1.0]
    rest = [r for r in scored if r not in doubtful]
    picked = doubtful[:n]
    room = n - len(picked)
    if room > 0:
        picked += random.Random(seed).sample(rest, min(room, len(rest)))
    return sorted(picked, key=lambda r: r.run_id)


@dataclass(frozen=True)
class Agreement:
    graded: int
    exact: float  # share of runs where your grade equals the judge's
    pass_fail: float  # share where both say "fully correct" or both say "not"
    mean_abs_diff: float
    disagreements: list[RunRow]


def agreement(rows: Sequence[RunRow]) -> Agreement:
    """Compare human and judge scores on the runs that have both."""
    both = [r for r in rows if r.human is not None and r.judge is not None]
    if not both:
        return Agreement(0, 0.0, 0.0, 0.0, [])
    diffs = [abs((r.human or 0.0) - (r.judge or 0.0)) for r in both]
    exact = sum(d < 1e-9 for d in diffs) / len(both)
    pass_fail = sum(((r.human or 0) >= 1.0) == ((r.judge or 0) >= 1.0) for r in both) / len(both)
    off = [r for r, d in zip(both, diffs, strict=True) if d >= 1e-9]
    return Agreement(len(both), exact, pass_fail, sum(diffs) / len(both), off)


def format_agreement(a: Agreement) -> str:
    if not a.graded:
        return f"No runs have both {HUMAN_KEY!r} and {JUDGE_KEY!r} yet. Grade some first."
    lines = [
        f"graded runs:            {a.graded}",
        f"exact agreement:        {a.exact:.2f}",
        f"pass/fail agreement:    {a.pass_fail:.2f}",
        f"mean |human - judge|:   {a.mean_abs_diff:.2f}",
    ]
    if a.disagreements:
        lines.append("disagreements (human vs judge):")
        lines += [f"  {r.human:.1f} vs {r.judge:.1f}  {r.question}" for r in a.disagreements]
    return "\n".join(lines)


# LangSmith calls. ``client`` is a ``langsmith.Client``.


def window_start(project: Any) -> datetime:
    """Where the run search starts: a minute before the experiment began.

    ``runs.query`` only looks back one day unless told otherwise, so an experiment
    from last week would come back empty without this. With no start time on the
    project, look back a year.
    """
    started = getattr(project, "start_time", None)
    if isinstance(started, datetime):
        if started.tzinfo is None:
            started = started.replace(tzinfo=UTC)
        return started - timedelta(minutes=1)
    return datetime.now(UTC) - timedelta(days=365)


async def fetch_rows(client: Any, experiment: str) -> list[RunRow]:
    project = client.read_project(project_name=experiment)
    rows = []
    async for run in client.runs.query(
        project_ids=[str(project.id)],
        is_root=True,
        min_start_time=window_start(project),
        selects=["ID", "START_TIME", "INPUTS", "FEEDBACK_STATS"],
    ):
        rows.append(to_row(run))
    return rows


def ensure_feedback_config(client: Any) -> None:
    """Make ``human_correctness`` a categorical key (correct / partial / incorrect)."""
    if list(client.list_feedback_configs(feedback_key=[HUMAN_KEY])):
        return
    client.create_feedback_config(
        HUMAN_KEY, feedback_config={"type": "categorical", "categories": CATEGORIES}
    )


async def create_queue(
    client: Any, experiment: str, n: int = DEFAULT_SAMPLE
) -> tuple[Any, list[RunRow]]:
    found = await fetch_rows(client, experiment)
    rows = select_for_review(found, n)
    if not rows:
        raise SystemExit(
            f"{experiment}: found {len(found)} runs, none with a {JUDGE_KEY!r} score to review."
        )
    ensure_feedback_config(client)
    queue = client.create_annotation_queue(
        name=f"judge-check {experiment}",
        description=f"{len(rows)} answers from {experiment}, to check the correctness judge.",
        rubric_instructions=RUBRIC,
        rubric_items=[
            {
                "feedback_key": HUMAN_KEY,
                "description": "Correct, partially correct or incorrect against the reference.",
                "is_required": True,
            }
        ],
    )
    items = [{"item_type": "RUN", "run_id": r.run_id} for r in rows]
    for item, row in zip(items, rows, strict=True):
        if row.start_time is not None:
            item["start_time"] = row.start_time.isoformat()
    await client.annotation_queues.items.create(str(queue.id), items=items)
    return queue, rows


def annotate(experiment: str, n: int = DEFAULT_SAMPLE) -> int:
    from langsmith import Client

    client = Client()
    queue, rows = asyncio.run(create_queue(client, experiment, n))
    doubtful = sum(1 for r in rows if r.judge is not None and r.judge < 1.0)
    print(f"Queue {queue.name!r}: {len(rows)} answers ({doubtful} the judge scored below 1).")
    print("Open LangSmith > Annotation queues, grade each one, then run:")
    print(f"  uv run mops-rag agreement {experiment}")
    return 0


def report(experiment: str) -> int:
    from langsmith import Client

    print(format_agreement(agreement(asyncio.run(fetch_rows(Client(), experiment)))))
    return 0
