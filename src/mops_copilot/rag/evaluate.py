"""Run a slice of the LangSmith eval set through the RAG graph.

Phase 2 records a baseline with simple, rule-based scores. Phase 3 adds LLM
judges for correctness and groundedness (see ``judges.py``), passed in as extra
evaluators.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date
from typing import Any

from mops_copilot.synth.publish import EVAL_DATASET

Outputs = dict[str, Any]
Evaluator = Callable[..., dict[str, Any]]


def _sources(reference_outputs: Outputs) -> set[str]:
    return set(reference_outputs.get("source_ids", []))


# Returned for questions no doc answers: retrieval and citation scores mean nothing there,
# so they get no score instead of a 0 that would drag the average down.
NO_SCORE: dict[str, Any] = {"results": []}


def retrieval_hit(outputs: Outputs, reference_outputs: Outputs) -> dict[str, Any]:
    """1 if any retrieved chunk came from a reference source doc."""
    sources = _sources(reference_outputs)
    if not sources:
        return NO_SCORE
    retrieved = {h["doc_id"] for h in outputs.get("hits", [])}
    return {"key": "retrieval_hit", "score": int(bool(retrieved & sources))}


def retrieval_recall(outputs: Outputs, reference_outputs: Outputs) -> dict[str, Any]:
    """Share of the reference source docs found among the retrieved chunks."""
    sources = _sources(reference_outputs)
    if not sources:
        return NO_SCORE
    retrieved = {h["doc_id"] for h in outputs.get("hits", [])}
    return {"key": "retrieval_recall", "score": len(retrieved & sources) / len(sources)}


def citation_hit(outputs: Outputs, reference_outputs: Outputs) -> dict[str, Any]:
    """1 if the answer cites at least one reference source doc."""
    sources = _sources(reference_outputs)
    if not sources:
        return NO_SCORE
    cited = set(outputs.get("citations", []))
    return {"key": "citation_hit", "score": int(bool(cited & sources))}


def citation_precision(outputs: Outputs, reference_outputs: Outputs) -> dict[str, Any]:
    """Share of cited docs that are reference sources. No citations scores 0."""
    sources = _sources(reference_outputs)
    if not sources:
        return NO_SCORE
    cited = set(outputs.get("citations", []))
    score = len(cited & sources) / len(cited) if cited else 0.0
    return {"key": "citation_precision", "score": score}


def answered(outputs: Outputs) -> dict[str, Any]:
    """1 if the copilot answered rather than saying it doesn't know."""
    return {"key": "answered", "score": int(not outputs.get("abstained", False))}


def _should_abstain(reference_outputs: Outputs) -> bool:
    return str(reference_outputs.get("answer", "")).startswith("I don't know")


def abstention(outputs: Outputs, reference_outputs: Outputs) -> dict[str, Any]:
    """1 if the copilot said it doesn't know exactly when no doc answers the question."""
    expected = _should_abstain(reference_outputs)
    got = bool(outputs.get("abstained", False))
    if got == expected:
        comment = "abstained correctly" if expected else "answered correctly"
    else:
        comment = "answered when it should abstain" if expected else "abstained wrongly"
    return {"key": "abstention", "score": int(got == expected), "comment": comment}


# A number in an answer: "$3,547,500", "27.3%", "3.15x", "$12k", "3.5 million".
# The lookbehind skips digits inside IDs such as C01 or pb_webinar_2.
_NUMBER = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?:\s*(million|thousand)\b|([kKmM])\b)?")
_SCALE = {"million": 1e6, "m": 1e6, "thousand": 1e3, "k": 1e3}


def _numbers_in(text: str) -> list[tuple[float, float]]:
    """Each number in ``text`` as (value, tolerance), tolerance from how it is rounded."""
    found = []
    for raw, word, letter in _NUMBER.findall(text):
        digits = raw.replace(",", "")
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        scale = _SCALE.get((word or letter).lower(), 1.0)
        found.append((float(digits) * scale, 0.5 * 10**-decimals * scale))
    return found


def fact_found(answer: str, value: Any) -> bool:
    """Whether ``answer`` states ``value``, allowing the rounding a person would use.

    Numbers match when the answer's figure rounds to the fact at the answer's own
    precision ($316 for 316.09, $3.5 million for 3,547,500). Dates (YYYY-MM-DD) match
    as "6 October" or "October 6". Other text matches case-insensitively.
    """
    if isinstance(value, bool):
        return str(value).lower() in answer.lower()
    if isinstance(value, int | float):
        return any(abs(n - value) <= tol + 1e-9 for n, tol in _numbers_in(answer))
    text = str(value)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        d = date.fromisoformat(text)
        month = d.strftime("%B")
        pattern = rf"\b{d.day}\s+{month}\b|\b{month}\s+{d.day}\b|{text}"
        return re.search(pattern, answer, re.IGNORECASE) is not None
    return text.lower() in answer.lower()


def facts_recall(outputs: Outputs, reference_outputs: Outputs) -> dict[str, Any]:
    """Share of the reference facts stated in the answer.

    Questions without facts return no score at all, so they do not count as perfect.
    """
    facts = reference_outputs.get("facts") or {}
    if not facts:
        return {"results": []}
    answer = outputs.get("answer", "")
    missing = [key for key, value in facts.items() if not fact_found(answer, value)]
    return {
        "key": "facts_recall",
        "score": (len(facts) - len(missing)) / len(facts),
        "comment": "missing: " + ", ".join(missing) if missing else "all facts found",
    }


EVALUATORS: list[Evaluator] = [
    retrieval_hit,
    retrieval_recall,
    citation_hit,
    citation_precision,
    answered,
    abstention,
    facts_recall,
]


def run_eval(
    target: Callable[[dict[str, Any]], Outputs],
    slice_name: str,
    experiment_prefix: str,
    metadata: dict[str, Any],
    dataset_name: str = EVAL_DATASET,
    extra_evaluators: list[Evaluator] | None = None,
) -> tuple[str, str]:
    """Run the slice; return a one-line summary and the experiment name."""
    from langsmith import Client

    client = Client()
    examples = list(client.list_examples(dataset_name=dataset_name, metadata={"slice": slice_name}))
    if not examples:
        raise SystemExit(f"No examples with slice={slice_name!r} in {dataset_name!r}.")
    results = client.evaluate(
        target,
        data=examples,
        evaluators=[*EVALUATORS, *(extra_evaluators or [])],
        experiment_prefix=experiment_prefix,
        metadata={"slice": slice_name, **metadata},
        max_concurrency=4,
    )
    return f"{len(examples)} examples: {results.experiment_name}", results.experiment_name


ScoreTable = dict[str, dict[str, float | None]]


def experiment_scores(names: list[str]) -> ScoreTable:
    """Average score per evaluator for each experiment, from LangSmith's project stats.

    One ``read_project`` call per experiment, so no runs are listed (``list_runs`` and
    ``get_experiment_results`` are deprecated and stop working in 2027).
    """
    from langsmith import Client

    client = Client()
    table: ScoreTable = {}
    for name in names:
        project = client.read_project(project_name=name, include_stats=True)
        stats = project.feedback_stats or {}
        table[name] = {key: s.get("avg") for key, s in stats.items() if isinstance(s, dict)}
    return table


def format_scores(table: ScoreTable) -> str:
    """One row per evaluator and one column per experiment, in the order given."""
    if not table:
        return "No experiments."
    names = list(table)
    keys = sorted({key for scores in table.values() for key in scores})
    if not keys:
        return "No scores yet: LangSmith may still be computing them, try again shortly."
    width = max(len(k) for k in keys)
    cols = [max(len(n), 4) for n in names]
    lines = [" " * width + "  " + "  ".join(n.rjust(c) for n, c in zip(names, cols, strict=True))]
    for key in keys:
        cells = []
        for name, c in zip(names, cols, strict=True):
            value = table[name].get(key)
            cells.append(("-" if value is None else f"{value:.2f}").rjust(c))
        lines.append(key.ljust(width) + "  " + "  ".join(cells))
    return "\n".join(lines)
