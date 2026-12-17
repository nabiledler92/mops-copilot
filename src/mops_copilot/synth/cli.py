"""`uv run mops-data <command>`: generate the synthetic world and publish it."""

from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from mops_copilot.synth.docs import build_docs
from mops_copilot.synth.evalset import build_evalset
from mops_copilot.synth.output import write_jsonl, write_world
from mops_copilot.synth.world import generate

DEFAULT_OUT = Path("data/generated")
DEFAULT_EVALS = Path("evals/eval_v0.jsonl")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mops-data")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="Build tables, docs and the eval set from a seed.")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--out", type=Path, default=DEFAULT_OUT)
    g.add_argument("--evals", type=Path, default=DEFAULT_EVALS)

    db = sub.add_parser("load-db", help="Load the generated CSVs into Postgres (DATABASE_URL).")
    db.add_argument("--data", type=Path, default=DEFAULT_OUT)
    db.add_argument("--no-truth", action="store_true", help="Skip the mops_truth answer keys.")

    hf = sub.add_parser("publish-hf", help="Upload to a Hugging Face dataset repo.")
    hf.add_argument("--data", type=Path, default=DEFAULT_OUT)
    hf.add_argument(
        "--repo", help="e.g. your-name/halvard-synthetic-marketing (default: HF_DATASET_REPO)"
    )

    ev = sub.add_parser("upload-evals", help="Upload the eval set as a LangSmith dataset.")
    ev.add_argument("--file", type=Path, default=DEFAULT_EVALS)
    ev.add_argument("--dataset", default="mops-copilot-eval-v0")
    mode = ev.add_mutually_exclusive_group()
    mode.add_argument(
        "--sync",
        action="store_true",
        help="update the existing dataset in place, matched by id (keeps experiments)",
    )
    mode.add_argument(
        "--replace",
        action="store_true",
        help="delete and recreate the dataset (deletes every experiment on it)",
    )

    args = parser.parse_args(argv)
    load_dotenv(find_dotenv(usecwd=True))
    if args.command == "generate":
        world = generate(args.seed)
        docs = build_docs(world)
        evals = build_evalset(world)
        manifest = write_world(world, docs, evals, args.out)
        write_jsonl(args.evals, evals)
        print(f"Seed {args.seed}: wrote {args.out} and {args.evals} ({len(evals)} questions)")
        for name, n in manifest["rows"].items():
            print(f"  {name}: {n}")
    elif args.command == "load-db":
        from mops_copilot.synth.publish import load_db

        print("Connecting to DATABASE_URL and loading (one transaction)...", flush=True)
        for table, n in load_db(args.data, include_truth=not args.no_truth).items():
            print(f"  {table}: {n} rows")
    elif args.command == "publish-hf":
        from mops_copilot.synth.publish import publish_hf

        print(publish_hf(args.data, args.repo))
    elif args.command == "upload-evals":
        from mops_copilot.synth.publish import sync_evals, upload_evals

        if args.sync:
            print(sync_evals(args.file, args.dataset))
        else:
            print(upload_evals(args.file, args.dataset, args.replace))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
