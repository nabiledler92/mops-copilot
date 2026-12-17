# Phase 3: hybrid keyword + vector search

Vector search finds chunks that *mean* the same as the question. It can miss a chunk
that shares the question's exact words, such as a name ("Brightlane"), an acronym
("ROAS") or an ID ("C05"), when the rest of the chunk is about other things. Keyword
search catches those. Hybrid search runs both and merges the two rankings.

## What's built and what you write

Built for you:

- `--hybrid` on `mops-rag ask` and `mops-rag eval` (or `RAG_HYBRID=true` in `.env`).
  The pipeline then calls `hybrid_search` in place of `search`, and the experiment
  metadata records `hybrid: true`.
- `tests/rag/test_hybrid.py`: 21 acceptance tests, xfail until you write the code.

You write, in `src/mops_copilot/rag/retriever.py` (each docstring is the contract):

1. `reciprocal_rank_fusion(rankings, k=60)`: pure Python, about ten lines. This is
   the piece to be able to rebuild in a live-coding interview.
2. `PgRetriever.keyword_search(query, k)`: one SQL query.
3. `PgRetriever.hybrid_search(query, k, candidates=20)`: glue between the two.

When the tests pass, delete `pytestmark` at the top of `tests/rag/test_hybrid.py`.

## Reciprocal rank fusion: hints

- Each ranking adds `1 / (k + rank)` per chunk, with `rank` counting from 1. Sum per
  chunk ID in a dict, then sort by `(-score, chunk_id)`.
- Use a `set` per ranking to skip an ID you have already seen in that ranking.
- Why ranks and not scores: cosine similarity (0 to 1) and text rank (any positive
  number) are on different scales, so adding them directly would let one dominate.
  Ranks put both on the same footing. `k` damps the gap between first and second
  place; 60 is the value from the original paper and the usual default.

## Keyword search: hints

- Postgres full-text search: `to_tsvector('english', text)` turns a chunk into stemmed
  words, a `tsquery` is what to look for, and `@@` tests whether they match.
- `plainto_tsquery('english', %(query)s)` stems the question and drops stop words, but
  it joins the words with AND (`'roa' & 'calcul'`), so a long question would match
  almost nothing. Turn it into OR: cast it to text, replace `' & '` with `' | '`, and
  cast back with `::tsquery`. A question of only stop words gives an empty string:
  return no rows for it.
- Order by `ts_rank_cd(to_tsvector('english', text), <your tsquery>) desc, chunk_id`.
- Select the same columns as `search`, including the cosine score, so `min_score`
  still means the same thing. That needs the query vector as a parameter too.
- A `with` clause (CTE) lets you build the tsquery once and use it in `where` and
  `order by`. Don't name its column `text`: the chunk table already has one.

## Hybrid search: hints

- Get `candidates` hits from each search, fuse their chunk IDs (vector ranking first),
  then map the first `k` IDs back to the `Hit` objects. A dict from chunk ID to `Hit`
  does it.
- Each search embeds the question, so `hybrid_search` embeds it twice. That's fine for
  now: it costs a few milliseconds with `bge-small`.

## Running the experiment

```powershell
uv run mops-rag ask "How do we work out the return we get on ad dollars?" --sources --hybrid
uv run mops-rag eval --slice docs --hybrid --prefix rag-v6-hybrid
uv run mops-rag scores rag-v4-chunk600-c53505a2 rag-v6-hybrid-XXXX
```

The baseline is `rag-v4-chunk600-c53505a2` (600-character chunks, `bge-small`, vector
only). Watch `retrieval_recall` on the multi-doc questions and `abstention` on the
unanswerable ones: keyword matches can pull in chunks that share a word but not the
meaning, and those chunks could tempt the model to answer when it shouldn't.
