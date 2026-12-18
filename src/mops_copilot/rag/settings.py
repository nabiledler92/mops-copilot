"""RAG settings, read from environment variables (and .env)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import find_dotenv, load_dotenv

from mops_copilot.rag.embed import DEFAULT_MODEL
from mops_copilot.rag.rerank import DEFAULT_CANDIDATES, DEFAULT_RERANK_MODEL


@dataclass(frozen=True)
class RagSettings:
    embedder: str  # "hf" (sentence-transformers) or "hash" (offline stand-in)
    embed_model: str
    top_k: int
    # Hits below this cosine score are ignored; if none are left the answer is
    # "I don't know" without a model call. Calibrate it with `mops-rag ask --sources`.
    min_score: float
    # Fuse keyword (Postgres full-text) and vector rankings instead of vector only.
    hybrid: bool = False
    # Rerank a shortlist of ``rerank_candidates`` hits with a cross-encoder, keep top_k.
    rerank: bool = False
    reranker: str = "hf"  # "hf" (cross-encoder) or "overlap" (offline stand-in)
    rerank_model: str = DEFAULT_RERANK_MODEL
    rerank_candidates: int = DEFAULT_CANDIDATES


def _flag(name: str) -> bool:
    return os.getenv(name, "").lower() in ("1", "true", "yes")


def load_rag_settings() -> RagSettings:
    load_dotenv(find_dotenv(usecwd=True))
    return RagSettings(
        embedder=os.getenv("EMBEDDER", "hf"),
        embed_model=os.getenv("EMBED_MODEL", DEFAULT_MODEL),
        top_k=int(os.getenv("RAG_TOP_K", "5")),
        min_score=float(os.getenv("RAG_MIN_SCORE", "0.3")),
        hybrid=_flag("RAG_HYBRID"),
        rerank=_flag("RAG_RERANK"),
        reranker=os.getenv("RERANKER", "hf"),
        rerank_model=os.getenv("RERANK_MODEL", DEFAULT_RERANK_MODEL),
        rerank_candidates=int(os.getenv("RAG_RERANK_CANDIDATES", str(DEFAULT_CANDIDATES))),
    )
