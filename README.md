# Marketing ops copilot

Ask a marketing or sales ops question in plain English ("Why did cost per lead rise in
October?") and get an answer with its sources. It reads campaign docs (RAG), pulls numbers
from a marketing database and CRM-style tools, and every step is traced in
[LangSmith](https://smith.langchain.com).

All data is public or synthetic.

## Status

**Phase 3: evals that drive the changes.** LLM judges for correctness and groundedness, a
harder 30-question docs slice, five retrieval experiments and a hand check of the judge.
The results are [below](#results-phase-3).

**Phase 2: RAG version 1.** Docs are chunked, embedded with an open Hugging Face model,
stored in pgvector and answered by Claude with citations. The chunker and retriever are
written by hand against [`specs/phase2_rag.md`](specs/phase2_rag.md).

**Phase 1: a synthetic marketing world and the first eval set.** A seeded generator builds a
made-up B2B company (Halvard Analytics) with ad spend, web sessions, leads, Apollo-style
outreach, Pipedrive-style deals, and 25 team documents whose numbers match the tables. Five
stories are planted in the data so answers can be checked, and a 42-question eval set covers
docs-only, data-only and mixed questions.

| Phase | What | Status |
|---|---|---|
| 0 | Foundations: repo, CI, secrets scanning, first trace | done |
| 1 | Synthetic marketing world and eval set v0 | done |
| 2 | RAG v1 | done |
| 3 | Evals that drive the changes | done |
| 4 | Agent and tools (text-to-SQL, CRM mocks) | in progress |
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
uv run mops-rag annotate rag-v4-chunk600-rerun-6d24744b   # grade 12 answers by hand in LangSmith
uv run mops-rag agreement rag-v4-chunk600-rerun-6d24744b  # how often the judge agrees with you
uv run mops-rag scores rag-v1-baseline-6fbd3c4d rag-v2-cite-precision-563665d2  # compare
```

Each question is a LangSmith trace with a `retrieve` step (chunks and scores) and a
`generate` step (prompt, Claude call, answer). Answers cite doc IDs such as
`[pb_webinar]`, and say "I don't know" when nothing relevant is retrieved. See
[`specs/phase2_rag.md`](specs/phase2_rag.md) for the design and the eval scores.

## Results (phase 3)

30 docs questions from `mops-copilot-eval-v0`: 14 direct, 6 paraphrased, 6 that need two
documents and 4 the docs can't answer. Each row is a LangSmith experiment; correctness and
groundedness are scored by Claude judges, the rest by code.

| Experiment | Correctness | Retrieval recall | Citation precision | Facts recall | Decision |
|---|---|---|---|---|---|
| Baseline: 1200-char chunks, bge-small, top 5 (`rag-v3-hard-baseline-1d27fad5`) | 0.88 | 0.92 | 0.94 | 0.97 | baseline |
| **600-char chunks, 100 overlap** (`rag-v4-chunk600-c53505a2`) | **0.90** | **0.98** | 0.94 | 0.91 | **kept** |
| same, rerun unchanged (`rag-v4-chunk600-rerun-6d24744b`) | 0.92 | 0.98 | 0.94 | 0.91 | noise check |
| 400-char chunks (`rag-v4-chunk400-06e91752`) | 0.73 | 0.88 | | | not kept |
| bge-base embeddings at 600 (`rag-v5-bge-base-6a8dcd4c`) | 0.92 | 0.96 | 0.96 | | not kept |
| Hybrid keyword + vector, RRF (`rag-v6-hybrid-8c7a0236`) | 0.85 | 0.94 | 0.93 | 0.94 | not kept |
| Cross-encoder reranker, top 20 → 5 (`rag-v7-rerank-d147a941`) | 0.92 | 0.94 | 0.92 | 0.94 | not kept |

**The change kept: 600-character chunks.** At 1,200 characters the metrics glossary was one
chunk, so the ROAS definition never ranked high enough and the copilot wrongly said it
didn't know; two-document questions also lost one of their sources. At 600 characters
retrieval recall went from 0.92 to 0.98 and retrieval hit from 0.96 to 1.00. 400 characters
cut definitions and their numbers apart and was much worse.

**How to read the table.** Running the kept setup twice gave correctness 0.90 and 0.92 and
identical retrieval scores, so the judges move by about 0.02 between runs and retrieval
does not move at all. Differences under 0.02 in correctness are noise.

**Tried and not kept.**
- *bge-base embeddings*: three times the size of bge-small, slightly lower recall; the
  correctness and precision gains are within the noise.
- *Hybrid search*: on two questions keyword matches pushed the chunk with the answer out of
  the top 5 and the copilot said the documents don't say. Details in
  [`specs/phase3_hybrid.md`](specs/phase3_hybrid.md).
- *Reranker* (`BAAI/bge-reranker-base`): fixed two partly correct answers and broke the two
  questions that need both the June and the September webinar documents, because it scores
  each chunk alone against the whole question. Median latency rose from 2.8 s to 15.4 s.

**Judge agreement.** I graded 12 answers from `rag-v4-chunk600-rerun-6d24744b` by hand in a
LangSmith annotation queue (`mops-rag annotate`, then `mops-rag agreement`). The 12 were the 5
the judge gave partial credit, plus 7 it marked correct, chosen at random.

| Graded | Exact agreement | Pass/fail agreement | Mean gap |
|---|---|---|---|
| 12 | 0.58 (7 of 12) | 0.58 | 0.21 |

All five disagreements go the same way: the judge gave 0.5 and I gave 1.0. Those questions are
the July tracking incident, backfilling its leads, the 6 October LinkedIn decision, the
webinar playbook change, and June against September cost per registration. On all seven
answers it marked correct, I agreed. So the judge never over-credits; it is stricter than a
human reader on answers that leave out a secondary detail from the reference.

What this means for the table: the correctness scores are a floor, not the true rate.
Because the judge is strict in the same way every run, comparing variants still works, and
the 600-character decision rests on retrieval recall, which is scored by code. Next step:
read the judge's reasoning on these five and either loosen the rubric or mark those
reference facts as optional.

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
