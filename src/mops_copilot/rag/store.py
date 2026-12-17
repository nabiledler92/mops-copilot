"""The chunk table in Postgres with pgvector.

Rows are keyed by ``(embedding_model, chunk_id)``, so several embedding models can
sit side by side for the phase 3 experiments. The ``embedding`` column has no fixed
dimension for the same reason; with a few hundred chunks an exact scan is fast, so
there is no vector index yet.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import psycopg

from mops_copilot.rag.models import Chunk

SCHEMA_SQL = """
create schema if not exists mops;
create schema if not exists extensions;
create extension if not exists vector with schema extensions;
create table if not exists mops.doc_chunks (
    embedding_model text not null,
    chunk_id text not null,
    doc_id text not null,
    chunk_index integer not null,
    title text not null default '',
    doc_type text not null default '',
    section text,
    text text not null,
    embedding vector not null,
    primary key (embedding_model, chunk_id)
);
"""

# Supabase installs extensions in the `extensions` schema; listing it lets `vector`
# and `<=>` resolve whichever schema pgvector lives in.
SEARCH_PATH = "set search_path to mops, extensions, public"


def connect(url: str) -> psycopg.Connection:
    conn = psycopg.connect(url, connect_timeout=20)
    conn.execute(SEARCH_PATH)
    conn.commit()
    return conn


def to_vector_literal(vector: Sequence[float]) -> str:
    """pgvector's text form, ``[0.1,0.2,...]``; pass it as a parameter and cast with
    ``::vector``."""
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


def ensure_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA_SQL.encode())
    conn.commit()


def replace_chunks(
    conn: psycopg.Connection,
    model: str,
    chunks: Sequence[Chunk],
    vectors: Sequence[Sequence[float]],
) -> int:
    """Replace every row for ``model`` with these chunks, in one transaction."""
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("delete from mops.doc_chunks where embedding_model = %s", (model,))
        cur.executemany(
            "insert into mops.doc_chunks (embedding_model, chunk_id, doc_id, chunk_index,"
            " title, doc_type, section, text, embedding)"
            " values (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)",
            [
                (
                    model,
                    c.chunk_id,
                    c.doc_id,
                    c.index,
                    c.title,
                    c.doc_type,
                    c.section,
                    c.text,
                    to_vector_literal(v),
                )
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )
    return len(chunks)


def load_chunks(conn: psycopg.Connection, model: str) -> list[tuple[Chunk, list[float]]]:
    """Every stored chunk for ``model`` with its vector, in chunk_id order."""
    rows = conn.execute(
        "select chunk_id, doc_id, chunk_index, title, doc_type, section, text,"
        " embedding::text from mops.doc_chunks where embedding_model = %s order by chunk_id",
        (model,),
    ).fetchall()
    return [
        (Chunk(r[0], r[1], r[2], r[6], r[3], r[4], r[5]), [float(x) for x in json.loads(r[7])])
        for r in rows
    ]
