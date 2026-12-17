"""Push a generated world to its three homes: Postgres (Supabase), a Hugging Face
dataset repo and a LangSmith dataset. Each step reads its credentials from
environment variables only."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from mops_copilot.synth.schema import PUBLIC, TABLES, TRUTH, TRUTH_TABLES, render_sql

EVAL_DATASET = "mops-copilot-eval-v0"


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise SystemExit(f"{name} is not set. Add it to your .env file (see .env.example).")
    return value


def load_db(data_dir: Path, include_truth: bool = True) -> dict[str, int]:
    """Create the schemas if needed, then replace every table's rows in one transaction.

    Only touches the ``mops`` and ``mops_truth`` schemas.
    """
    import psycopg

    url = _require("DATABASE_URL")
    targets = [(PUBLIC, n, c, data_dir / "tables" / f"{n}.csv") for n, c in TABLES.items()]
    if include_truth:
        targets += [(TRUTH, n, c, data_dir / "truth" / f"{n}.csv") for n, c in TRUTH_TABLES.items()]
    for *_, path in targets:
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run `uv run mops-data generate` first.")

    counts: dict[str, int] = {}
    with psycopg.connect(url, connect_timeout=20) as conn, conn.cursor() as cur:
        cur.execute(render_sql().encode())
        for schema, name, cols, path in targets:
            cur.execute(f"truncate table {schema}.{name}".encode())
            col_list = ", ".join(c for c, _ in cols)
            sql = f"copy {schema}.{name} ({col_list}) from stdin with (format csv, header true)"
            with cur.copy(sql.encode()) as copy:
                copy.write(path.read_bytes())
            cur.execute(f"select count(*) from {schema}.{name}".encode())
            row = cur.fetchone()
            counts[f"{schema}.{name}"] = int(row[0]) if row else 0
    return counts


def publish_hf(data_dir: Path, repo_id: str | None = None) -> str:
    from huggingface_hub import HfApi

    repo = repo_id or _require("HF_DATASET_REPO")
    _require("HF_TOKEN")
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", exist_ok=True, private=False)
    seed = json.loads((data_dir / "manifest.json").read_text())["seed"]
    api.upload_folder(
        repo_id=repo,
        repo_type="dataset",
        folder_path=data_dir,
        commit_message=f"Regenerate from seed {seed}",
        allow_patterns=[
            "README.md",
            "manifest.json",
            "docs.jsonl",
            "eval_v0.jsonl",
            "tables/*.csv",
            "truth/*.csv",
            "docs/*.md",
        ],
    )
    return f"https://huggingface.co/datasets/{repo}"


def read_evals(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def upload_evals(path: Path, dataset_name: str = EVAL_DATASET, replace: bool = False) -> str:
    from langsmith import Client

    _require("LANGSMITH_API_KEY")
    items = read_evals(path)
    client = Client()
    if client.has_dataset(dataset_name=dataset_name):
        if not replace:
            raise SystemExit(
                f"LangSmith dataset {dataset_name!r} already exists. "
                "Pass --replace to delete and recreate it."
            )
        client.delete_dataset(dataset_name=dataset_name)
    ds = client.create_dataset(
        dataset_name,
        description="Marketing ops copilot eval set v0: docs-only, data-only and mixed "
        "questions over the synthetic Halvard Analytics world.",
    )
    client.create_examples(
        dataset_id=ds.id,
        examples=[
            {
                "inputs": {"question": it["question"]},
                "outputs": {
                    "answer": it["reference_answer"],
                    "source_ids": it["source_ids"],
                    "facts": it["facts"],
                },
                "metadata": {"id": it["id"], "slice": it["slice"]},
            }
            for it in items
        ],
    )
    return f"{dataset_name}: {len(items)} examples"
