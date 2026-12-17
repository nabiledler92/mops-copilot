# Marketing ops copilot

Ask a marketing or sales ops question in plain English ("Why did cost per lead rise in
October?") and get an answer with its sources. It reads campaign docs (RAG), pulls numbers
from a marketing database and CRM-style tools, and every step is traced in
[LangSmith](https://smith.langchain.com).

All data is public or synthetic.

## Status

**Phase 0: foundations.** A one-node LangGraph makes a single Claude call, traced to the
LangSmith project `mops-copilot-dev`. CI runs ruff, mypy, pytest and gitleaks on every pull
request.

| Phase | What | Status |
|---|---|---|
| 0 | Foundations: repo, CI, secrets scanning, first trace | in progress |
| 1 | Synthetic marketing world and eval set v0 | |
| 2 | RAG v1 | |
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
tests/        unit tests, no network needed
```
