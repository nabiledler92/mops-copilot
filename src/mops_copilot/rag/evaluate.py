"""Run a slice of the LangSmith eval set through the RAG graph.

Phase 2 records a baseline with simple, rule-based scores. Phase 3 adds an LLM
judge for correctness and groundedness.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from mops_copilot.synth.publish import EVAL_DATASET

Outputs = dict[str, Any]


def _sources(reference_outputs: Outputs) -> set[str]:
    return set(reference_outputs.get("source_ids", []))


def retrieval_hit(outputs: Outputs, reference_outputs: Outputs) -> dict[str, Any]:
    """1 if any retrieved chunk came from a reference source doc."""
    retrieved = {h["doc_id"] for h in outputs.get("hits", [])}
    return {"key": "retrieval_hit", "score": int(bool(retrieved & _sources(reference_outputs)))}


def retrieval_recall(outputs: Outputs, reference_outputs: Outputs) -> dict[str, Any]:
    """Share of the reference source docs found among the retrieved chunks."""
    sources = _sources(reference_outputs)
    retrieved = {h["doc_id"] for h in outputs.get("hits", [])}
    score = len(retrieved & sources) / len(sources) if sources else 0.0
    return {"key": "retrieval_recall", "score": score}


def citation_hit(outputs: Outputs, reference_outputs: Outputs) -> dict[str, Any]:
    """1 if the answer cites at least one reference source doc."""
    cited = set(outputs.get("citations", []))
    return {"key": "citation_hit", "score": int(bool(cited & _sources(reference_outputs)))}


def citation_precision(outputs: Outputs, reference_outputs: Outputs) -> dict[str, Any]:
    """Share of cited docs that are reference sources. No citations scores 0."""
    cited = set(outputs.get("citations", []))
    score = len(cited & _sources(reference_outputs)) / len(cited) if cited else 0.0
    return {"key": "citation_precision", "score": score}


def answered(outputs: Outputs) -> dict[str, Any]:
    """1 if the copilot answered rather than saying it doesn't know. Every question
    in eval set v0 has an answer, so this should be 1."""
    return {"key": "answered", "score": int(not outputs.get("abstained", False))}


EVALUATORS = [retrieval_hit, retrieval_recall, citation_hit, citation_precision, answered]


def run_eval(
    target: Callable[[dict[str, Any]], Outputs],
    slice_name: str,
    experiment_prefix: str,
    metadata: dict[str, Any],
    dataset_name: str = EVAL_DATASET,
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
        evaluators=EVALUATORS,  # type: ignore[arg-type]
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
