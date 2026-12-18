"""Wire the real pieces together: Postgres, the embedder, the retriever and Claude.
Shared by the CLI and the Streamlit app."""

from __future__ import annotations

import os
from typing import Any

from mops_copilot.config import load_settings
from mops_copilot.graph import make_claude_call
from mops_copilot.rag import store
from mops_copilot.rag.embed import Embedder, make_embedder
from mops_copilot.rag.graph import RAG_SYSTEM_PROMPT, build_rag_graph
from mops_copilot.rag.rerank import Retrieve, make_reranker, reranking
from mops_copilot.rag.retriever import PgRetriever
from mops_copilot.rag.settings import RagSettings, load_rag_settings


def database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL is not set. Add it to your .env file.")
    return url


def build_pipeline(rag: RagSettings | None = None, embedder: Embedder | None = None) -> Any:
    """The compiled graph, ready for ``.invoke({"question": ...})``."""
    rag = rag or load_rag_settings()
    settings = load_settings()
    embedder = embedder or make_embedder(rag.embedder, rag.embed_model)
    retriever = PgRetriever(store.connect(database_url()), embedder)
    call = make_claude_call(settings.anthropic_model, settings.max_tokens, system=RAG_SYSTEM_PROMPT)
    retrieve: Retrieve = retriever.hybrid_search if rag.hybrid else retriever.search
    if rag.rerank:
        reranker = make_reranker(rag.reranker, rag.rerank_model)
        retrieve = reranking(retrieve, reranker, rag.rerank_candidates)
    return build_rag_graph(retrieve, call, top_k=rag.top_k, min_score=rag.min_score)
