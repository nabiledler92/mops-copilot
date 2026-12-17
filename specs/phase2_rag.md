# Phase 2: RAG version 1

**Goal:** ask a question about the Halvard Analytics docs and get a short answer that
cites doc IDs, or "I don't know" when the docs don't cover it. Every run is a
LangSmith trace with a `retrieve` step and a `generate` step.

**Done when:** docs-only questions come back with correct citations, and the docs
slice of eval set v0 has been run once as a LangSmith experiment (the baseline).

## What's built and what you write

| Piece | File | Who |
|---|---|---|
| Load markdown (front matter) and PDF | `rag/loaders.py` | built |
| **Chunker** | `rag/chunker.py` | **you** |
| Embeddings: local Hugging Face model, offline hash stand-in | `rag/embed.py` | built |
| pgvector table `mops.doc_chunks`, insert and load | `rag/store.py` | built |
| **Retriever**: `cosine_top_k` and `PgRetriever.search` | `rag/retriever.py` | **you** |
| Ingest: load, chunk, embed, store | `rag/ingest.py` | built |
| Graph: retrieve, then generate with citations | `rag/graph.py` | built |
| Baseline eval with rule-based scores | `rag/evaluate.py` | built |
| CLI `mops-rag ingest / ask / eval` | `rag/cli.py` | built |
| Streamlit chat | `app/streamlit_app.py` | built |

The contract for each of your functions is in its docstring, and every point has a
test in `tests/rag/test_chunker.py` or `tests/rag/test_retriever.py`. Those tests
are marked xfail while your function raises `NotImplementedError`. Once it doesn't,
a failing assertion fails CI. When they all pass, delete the `pytestmark = ...xfail`
line at the top of each file.

```powershell
uv run pytest tests/rag/test_chunker.py -x       # stop at the first failure
uv run pytest tests/rag/test_retriever.py -x     # the pgvector tests need TEST_DATABASE_URL
```

## Your chunker: hints, not answers

- Split into sections at heading lines first. Pack small neighbouring sections
  together while they fit.
- A section that's too long: recurse with a list of separators, `"\n\n"` then `"\n"`.
  Only when a single line is too long, cut by characters and step back by `overlap`.
- Keep track of the heading for each piece so `section` is right.
- Number the chunks at the very end, after any empty pieces are dropped.

Things worth being able to explain in an interview: why overlap exists, why headings
make better boundaries than a fixed window, and what chunk size trades off
(precise matches against enough context to answer). Phase 3 measures that.

## Your retriever: hints

- `cosine_top_k` is about ten lines: score, sort by `(-score, chunk_id)`, slice.
- In SQL, `<=>` is pgvector's cosine *distance*, so similarity is `1 - distance`.
  Order by the score descending, then `chunk_id`, and `limit` k.
- Send the vector as a parameter: `%s::vector` with `store.to_vector_literal(v)`.
- `store.load_chunks` shows how to turn a row back into a `Chunk`.
- To test against Postgres on Windows, either point `TEST_DATABASE_URL` at a
  throwaway Supabase project, or run Postgres with pgvector in Docker:
  `docker run -d -p 54329:5432 -e POSTGRES_PASSWORD=pg pgvector/pgvector:pg16`,
  then `TEST_DATABASE_URL=postgresql://postgres:pg@localhost:54329/postgres`.
  The tests only write rows under the model names `pytest-*` and delete them after.

## Running it

```powershell
uv sync --all-extras                           # adds sentence-transformers and Streamlit
uv run mops-rag ingest                         # 25 docs -> chunks -> mops.doc_chunks
uv run mops-rag ask "What did we change in the webinar playbook after June?" --sources
uv run streamlit run app/streamlit_app.py
uv run mops-rag eval --slice docs              # the baseline experiment in LangSmith
```

`--embedder hash` runs everything without downloading a model (useful before
the extras are installed), but its retrieval is poor; the baseline should use the
default Hugging Face model, `BAAI/bge-small-en-v1.5`.

## Design choices

- **Doc IDs, not chunk IDs, are cited.** The eval set's `source_ids` are doc IDs, and
  a reader wants "the webinar playbook", not "chunk 3 of it".
- **Citations are checked.** Any `[id]` in the answer that wasn't retrieved is
  dropped, so a citation always points at a real source.
- **Two ways to say "I don't know".** If no chunk scores at least `RAG_MIN_SCORE`,
  the graph answers without calling the model. Otherwise the prompt tells Claude to
  reply with the same sentence when the documents don't answer the question.
  Calibrate the threshold with `mops-rag ask ... --sources`: look at the scores of
  good and off-topic questions.
- **One table, many models.** Rows are keyed by `(embedding_model, chunk_id)` and
  the vector column has no fixed size, so phase 3 can compare embedding models side
  by side. A few hundred chunks don't need a vector index yet.
- **Retrieved text is data.** The system prompt says to ignore instructions inside
  documents. Phase 5 tests this properly.

## Baseline scores (phase 2)

`mops-rag eval` scores each docs question with:

| Score | Meaning |
|---|---|
| `retrieval_hit` | at least one retrieved chunk is from a reference source doc |
| `retrieval_recall` | share of the reference source docs that were retrieved |
| `citation_hit` | the answer cites at least one reference source doc |
| `citation_precision` | share of cited docs that are reference sources |
| `answered` | the copilot answered instead of saying it doesn't know |

Correctness and groundedness need an LLM judge; they arrive in phase 3.
