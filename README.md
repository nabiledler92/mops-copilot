# Marketing ops copilot

Ask a marketing or sales ops question in plain English ("Why did cost per lead rise in
October?") and get an answer with its sources. It reads campaign docs (RAG), pulls numbers
from a marketing database and CRM-style tools, and every step is traced in
[LangSmith](https://smith.langchain.com).

All data is public or synthetic.

## Status

**Phase 2: RAG version 1** (in progress). The pipeline around retrieval is built; the
chunker and retriever are being written by hand against the spec in
[`specs/phase2_rag.md`](specs/phase2_rag.md).

**Phase 1: a synthetic marketing world and the first eval set.** A seeded generator builds a
made-up B2B company (Halvard Analytics) with ad spend, web sessions, leads, Apollo-style
outreach, Pipedrive-style deals, and 25 team documents whose numbers match the tables. Five
stories are planted in the data so answers can be checked, and a 42-question eval set covers
docs-only, data-only and mixed questions.

| Phase | What | Status |
|---|---|---|
| 0 | Foundations: repo, CI, secrets scanning, first trace | done |
| 1 | Synthetic marketing world and eval set v0 | done |
| 2 | RAG v1 | in progress |
| 3 | Evals that drive the changes | |
| 4 | Agent and tools (text-to-SQL, CRM mocks) | |
| 5 | Guardrails | |
| 6 | Login, roles, Next.js front end | |
| 7 | Cost and speed control | |
| 8 | Production: Docker, Terraform, evals in CI | |
| 9 | Packaging | |

## Run it

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # then add ANTHROPIC_API_KEY and LANGSMITH_API_KEY
uv run mops-ask "What is a good cost per lead for B2B SaaS webinars?"
```

Then open the `mops-copilot-dev` project in LangSmith to see the trace: the graph run, the
`answer` node and the Claude call, with tokens and latency.

## Ask the docs (phase 2)

```bash
uv sync --all-extras            # adds local Hugging Face embeddings and Streamlit
uv run mops-rag ingest              # chunk (600 chars, 100 overlap) + embed the 25 docs into pgvector
uv run mops-rag ask "Why was the Meta lookalike test stopped early?" --sources
uv run streamlit run app/streamlit_app.py
uv run mops-rag eval --slice docs   # experiment in LangSmith, with the LLM judges (--no-judges to skip)
uv run mops-rag eval --slice docs --hybrid   # keyword + vector search (see specs/phase3_hybrid.md)
uv run mops-rag eval --slice docs --rerank   # rerank the top 20 with a cross-encoder, keep 5
uv run mops-rag scores rag-v1-baseline-6fbd3c4d rag-v2-cite-precision-563665d2  # compare
```

Each question is a LangSmith trace with a `retrieve` step (chunks and scores) and a
`generate` step (prompt, Claude call, answer). Answers cite doc IDs such as
`[pb_webinar]`, and say "I don't know" when nothing relevant is retrieved. See
[`specs/phase2_rag.md`](specs/phase2_rag.md) for the design and the eval scores.

## The synthetic world (phase 1)

```bash
uv run mops-data generate          # tables, docs and eval set from seed 42
uv run mops-data load-db           # into Postgres/Supabase (needs DATABASE_URL)
uv run mops-data publish-hf        # Hugging Face dataset (needs HF_TOKEN, HF_DATASET_REPO)
uv run mops-data upload-evals      # LangSmith dataset mops-copilot-eval-v0
uv run mops-data upload-evals --sync   # after editing the eval set: update in place, keep experiments
```

`generate` writes to `data/generated/` (git-ignored, rebuilt from the seed) and
`evals/eval_v0.jsonl` (committed, so changes to the eval set show up in review).
`load-db` creates and refills only the `mops` and `mops_truth` schemas, so it is safe to
rerun.

| What | Where |
|---|---|
| Fixed facts and planted stories | `src/mops_copilot/synth/catalog.py` |
| Table generator | `src/mops_copilot/synth/world.py` |
| Metric definitions (shared by docs, evals and tests) | `src/mops_copilot/synth/metrics.py` |
| Documents | `src/mops_copilot/synth/docs.py` |
| Eval set | `src/mops_copilot/synth/evalset.py`, `evals/eval_v0.jsonl` |
| Postgres schema | `src/mops_copilot/synth/schema.py`, `sql/schema.sql` |

Planted stories: the October CPL rise after LinkedIn Retargeting is paused, the July
Google tracking bug, the June and September webinars, the outbound sequence A/B test and
the failed Meta test. The `mops_truth` schema holds answer keys for the golden record work
(which records are the same company or person); never give the copilot access to it.

## Develop

```bash
uv run ruff format . && uv run ruff check .
uv run mypy
uv run pytest
```

Every change goes through a branch and a pull request. Keys live only in environment
variables (`.env` locally, repository or host secrets elsewhere); gitleaks scans the full
history in CI.

## Layout

```
src/mops_copilot/
  config.py   settings from environment variables
  graph.py    the LangGraph (phase 0: one node, one model call)
  cli.py      `mops-ask` command
  synth/      phase 1 synthetic world and eval set (`mops-data` command)
evals/        eval set v0
sql/          Postgres schema (generated from synth/schema.py)
tests/        unit tests; the database test runs when TEST_DATABASE_URL is set
```
