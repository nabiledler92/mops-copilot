"""`uv run mops-rag <command>`: ingest the docs, ask a question, run an eval, show scores."""

from __future__ import annotations

import argparse
import os
from dataclasses import replace
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from mops_copilot.rag.settings import RagSettings, load_rag_settings

DEFAULT_DOCS = Path("data/generated/docs")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mops-rag")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--embedder", choices=["hf", "hash"], help="override EMBEDDER (default: hf)"
    )
    common.add_argument(
        "--hybrid", action="store_true", help="fuse keyword and vector search (RAG_HYBRID)"
    )
    common.add_argument(
        "--rerank",
        action="store_true",
        help="rerank a shortlist with a cross-encoder (RAG_RERANK)",
    )
    common.add_argument(
        "--reranker", choices=["hf", "overlap"], help="override RERANKER (default: hf)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ing = sub.add_parser(
        "ingest", parents=[common], help="Chunk, embed and store the docs in pgvector."
    )
    ing.add_argument(
        "dirs", nargs="*", type=Path, help=f"folders of .md/.pdf (default {DEFAULT_DOCS})"
    )
    ing.add_argument("--max-chars", type=int, default=None)
    ing.add_argument("--overlap", type=int, default=None)

    ask = sub.add_parser("ask", parents=[common], help="Answer one question from the docs.")
    ask.add_argument("question", nargs="+")
    ask.add_argument("--k", type=int, default=None)
    ask.add_argument("--sources", action="store_true", help="print retrieved chunks and scores")

    ev = sub.add_parser(
        "eval", parents=[common], help="Run an eval slice as a LangSmith experiment."
    )
    ev.add_argument("--slice", default="docs", choices=["docs", "data", "mixed"])
    ev.add_argument("--k", type=int, default=None)
    ev.add_argument("--prefix", default="rag-v1-baseline")
    ev.add_argument(
        "--no-judges", action="store_true", help="skip the LLM judges (correctness, groundedness)"
    )

    sc = sub.add_parser("scores", help="Average scores of one or more LangSmith experiments.")
    sc.add_argument(
        "experiments", nargs="+", help="experiment names, e.g. rag-v1-baseline-6fbd3c4d"
    )

    an = sub.add_parser(
        "annotate", help="Load a sample of an experiment's answers into a LangSmith queue."
    )
    an.add_argument("experiment", help="e.g. rag-v4-chunk600-rerun-6d24744b")
    an.add_argument("--n", type=int, default=12, help="how many answers to grade (default 12)")

    ag = sub.add_parser("agreement", help="Compare your queue grades with the judge's.")
    ag.add_argument("experiment")

    args = parser.parse_args(argv)
    load_dotenv(find_dotenv(usecwd=True))
    if args.command == "scores":
        return _scores(args.experiments)
    if args.command in ("annotate", "agreement"):
        from mops_copilot.rag import annotate

        if args.command == "annotate":
            return annotate.annotate(args.experiment, args.n)
        return annotate.report(args.experiment)
    rag = load_rag_settings()
    if args.embedder:
        rag = replace(rag, embedder=args.embedder)
    if rag.embedder == "hash" and "RAG_MIN_SCORE" not in os.environ:
        rag = replace(rag, min_score=0.0)  # hash scores are low; don't filter them out
    if getattr(args, "hybrid", False):
        rag = replace(rag, hybrid=True)
    if getattr(args, "rerank", False):
        rag = replace(rag, rerank=True)
    if getattr(args, "reranker", None):
        rag = replace(rag, reranker=args.reranker)
    if getattr(args, "k", None):
        rag = replace(rag, top_k=args.k)

    if args.command == "ingest":
        return _ingest(args, rag.embedder, rag.embed_model)
    if args.command == "ask":
        return _ask(" ".join(args.question), args.sources, rag)
    return _eval(args.slice, args.prefix, rag, judges=not args.no_judges)


def _ingest(args: argparse.Namespace, kind: str, model: str) -> int:
    from mops_copilot.rag import chunker, store
    from mops_copilot.rag.embed import make_embedder
    from mops_copilot.rag.ingest import ingest
    from mops_copilot.rag.loaders import load_dir
    from mops_copilot.rag.pipeline import database_url

    dirs = args.dirs or [DEFAULT_DOCS]
    for d in dirs:
        if not d.is_dir():
            raise SystemExit(f"{d} is not a folder. Run `uv run mops-data generate` first?")
    docs = [doc for d in dirs for doc in load_dir(d)]
    embedder = make_embedder(kind, model)
    print(f"Embedding {len(docs)} documents with {embedder.name}...", flush=True)
    with store.connect(database_url()) as conn:
        report = ingest(
            conn,
            embedder,
            docs,
            max_chars=args.max_chars or chunker.DEFAULT_MAX_CHARS,
            overlap=args.overlap if args.overlap is not None else chunker.DEFAULT_OVERLAP,
        )
    for doc_id, n in report.per_doc.items():
        print(f"  {doc_id}: {n} chunks")
    print(f"Stored {report.chunks} chunks from {report.documents} docs as {report.model}.")
    return 0


def _ask(question: str, sources: bool, rag: RagSettings) -> int:
    from mops_copilot.rag.pipeline import build_pipeline

    result = build_pipeline(rag).invoke({"question": question})
    print(result["answer"])
    if result.get("citations"):
        print("\nSources: " + ", ".join(result["citations"]))
    if sources:
        print("\nRetrieved:")
        for h in result.get("hits", []):
            first_line = h["text"].splitlines()[0][:70] if h["text"] else ""
            print(f"  {h['score']:.3f}  {h['chunk_id']:<24} {first_line}")
    return 0


def _eval(slice_name: str, prefix: str, rag: RagSettings, judges: bool = True) -> int:
    from mops_copilot.config import load_settings
    from mops_copilot.rag.evaluate import run_eval
    from mops_copilot.rag.judges import make_claude_judge, make_judge_evaluators
    from mops_copilot.rag.pipeline import build_pipeline

    settings = load_settings()

    graph = build_pipeline(rag)

    def target(inputs: dict[str, object]) -> dict[str, object]:
        out = graph.invoke({"question": inputs["question"]})
        return {
            "answer": out["answer"],
            "citations": out.get("citations", []),
            "hits": out.get("hits", []),
            "abstained": out.get("abstained", False),
        }

    meta = {
        "embedder": rag.embedder,
        "embed_model": rag.embed_model,
        "top_k": rag.top_k,
        "min_score": rag.min_score,
        "hybrid": rag.hybrid,
        "rerank": rag.rerank,
        "rerank_model": (rag.rerank_model if rag.reranker == "hf" else rag.reranker)
        if rag.rerank
        else None,
        "rerank_candidates": rag.rerank_candidates if rag.rerank else None,
        "model": settings.anthropic_model,
        "judge_model": settings.anthropic_model if judges else None,
    }
    extra = make_judge_evaluators(make_claude_judge(settings.anthropic_model)) if judges else []
    summary, name = run_eval(target, slice_name, prefix, meta, extra_evaluators=extra)
    print(summary)
    print(f"Scores (once LangSmith has computed them): uv run mops-rag scores {name}")
    return 0


def _scores(names: list[str]) -> int:
    from mops_copilot.rag.evaluate import experiment_scores, format_scores

    print(format_scores(experiment_scores(names)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
