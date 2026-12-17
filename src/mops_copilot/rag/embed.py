"""Turn text into vectors.

``SentenceTransformerEmbedder`` runs an open Hugging Face model on your machine, so
calls cost nothing. ``HashEmbedder`` needs no model download; it is for tests and
for trying the pipeline before ``uv sync --all-extras``.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Any, Protocol

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# bge v1.5 models embed queries with this instruction and documents without it.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    @property
    def name(self) -> str: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """A sentence-transformers model from the Hugging Face Hub, run locally.

    The first use downloads the model (about 130 MB for bge-small) into the
    Hugging Face cache.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, batch_size: int = 32) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on the extra
            raise SystemExit(
                "sentence-transformers is not installed. Run `uv sync --all-extras`, "
                "or use --embedder hash to try the pipeline without it."
            ) from exc
        self._model: Any = SentenceTransformer(model_name)
        self._name = model_name
        self.batch_size = batch_size
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    @property
    def name(self) -> str:
        return self._name

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(
            list(texts), batch_size=self.batch_size, normalize_embeddings=True
        )
        return [[float(x) for x in v] for v in vectors]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([self.query_prefix + text])[0]


class HashEmbedder:
    """Bag of words hashed into a fixed number of buckets, then normalised.

    It only matches shared words, so retrieval quality is poor, but it is fast,
    deterministic and offline.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    @property
    def name(self) -> str:
        return f"hash-{self.dim}"

    def _vector(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim
            v[bucket] += 1.0
        norm = math.sqrt(sum(x * x for x in v))
        return [x / norm for x in v] if norm else v

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def make_embedder(kind: str, model_name: str = DEFAULT_MODEL) -> Embedder:
    if kind == "hash":
        return HashEmbedder()
    if kind == "hf":
        return SentenceTransformerEmbedder(model_name)
    raise ValueError(f"unknown embedder {kind!r}: use 'hf' or 'hash'")
