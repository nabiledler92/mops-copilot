# Phase 4: agent and tools

Phase 2 answers from the docs. Phase 4 adds the numbers: a LangGraph router decides
whether a question needs the docs, the marketing data, the CRM or a mix, and calls the
right tools. The 15 data and 13 mixed questions in `mops-copilot-eval-v0` measure it.

**Done when** the data and mixed slices pass a threshold (set below, from a first run)
and every failure is tagged in LangSmith with why it failed.

## Pieces, in build order

Each is its own pull request.

1. **SQL checker** (you write it). `src/mops_copilot/agent/sql_checker.py`: the
   contract is the `check_sql` docstring, the acceptance test is
   `tests/agent/test_sql_checker.py` (52 tests, xfail until it is written).
   Read-only views in `sql/views.sql`.
2. **Read-only access.** Apply `sql/views.sql`, and add a `mops_reader` role that can
   only `select` on `mops_views` (no `mops`, no `mops_truth`). The tool connects as
   that role, in a read-only transaction with a 5-second statement timeout.
3. **Metrics glossary for SQL.** One file that turns the glossary playbook's
   definitions (CPL, blended paid CPL, ROAS, win rate, reply rate ...) into SQL
   fragments over the views, generated from `synth/metrics.py`, so the docs, the
   reference answers and the SQL all agree. It goes into the text-to-SQL prompt.
4. **Text-to-SQL tool.** Question → Claude writes SQL (with the view schemas and the
   glossary) → `check_sql` → run → rows back to the model. A rejected or failed query
   goes back to the model once with the error, then the tool gives up.
5. **CRM tools.** Mock Apollo and Pipedrive APIs as small FastAPI apps over the
   synthetic tables (sequences and enrollments; deals, stages, owners), with tools
   that call them. They show the agent working through an API, not only SQL.
6. **Router.** A LangGraph node classifies the question as `docs`, `data`, `crm` or
   `mixed` and runs the tools; `mixed` runs the docs retriever and the data tools, then
   answers from both. Every tool call is a span in the trace.
7. **Evals.** Data and mixed slices with: the existing correctness judge; a
   *numbers* evaluator in code (the figures in the answer match the reference within
   rounding); and *route accuracy* (the router's label against the slice). Failures
   get a LangSmith tag: `wrong_route`, `sql_rejected`, `sql_error`, `wrong_number`,
   `missing_doc`, `other`. Before the first run:
   - **Docs-only baseline first.** Run the phase 3 pipeline (chunk 600, no tools) on
     the data and mixed slices and record it as the baseline experiment, so the
     agent's gain is measured against it rather than assumed.
   - **Score only doc sources in the retrieval and citation metrics.** Answers now
     cite SQL results and CRM calls as well as docs. Retrieval recall, retrieval
     hit and the citation metrics count only doc IDs, on both sides, and skip a
     question whose reference has no doc sources (most of the data slice) instead
     of scoring it 0 or 1.
   - **Pass SQL results to the groundedness judge.** The judge sees what the
     answer was built from: the retrieved chunks *and* the rows each SQL query
     returned (with the query) and each CRM tool result. Otherwise a correct number
     from the database reads as made up.
   - **Align the route labels with the slices.** The router's labels are `docs`,
     `data`, `crm` and `mixed` (not `mix`), so they match the slice names. Route
     accuracy counts `data` or `crm` as right for a data-slice question (CRM
     questions such as win rate and pipeline are in that slice), and only the slice
     name otherwise.
   - **Set today as 31 October 2026 in the prompt.** The synthetic world ends on 31
     October 2026, and questions such as "the last webinar" or "open pipeline" depend
     on the date. The router, text-to-SQL and answer prompts all say "Today is 31
     October 2026", so every run reads relative dates the same way, whatever the
     real date.
8. **Public data.** Rerun the data questions on a public dataset loaded into the same
   views, to check the tools don't only work on our own synthetic world.

## Why the checker is not the only guard

`check_sql` parses the query and only lets a single read-only `SELECT` over
`mops_views` through, with a row limit. A parser can be fooled by syntax it doesn't
know, so the database also refuses: the role can't see anything else, the transaction
is read-only and the timeout stops a runaway query. Any one of the three should be
enough on its own.

## The checker: hints

- Work on the parsed tree, never on the SQL string: `select * from "mops".leads` and
  comments defeat string matching.
- Collect CTE names first; a bare table name is fine only if it is one of them.
- Return `tree.sql(dialect="postgres")`, not the input, so what runs is what you
  checked (including the limit you set).
- The tests that probably take longest: `limit all`, `select ... into`, a `delete`
  hidden inside a `WITH`, and functions sqlglot knows by name (`version()` arrives as
  `CURRENT_VERSION`) versus ones it doesn't (`exp.Anonymous`).

When the tests pass, delete `pytestmark` at the top of `tests/agent/test_sql_checker.py`.
