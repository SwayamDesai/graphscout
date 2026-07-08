"""pgvector index: dense vectors (HNSW) + lexical full-text (GIN), for hybrid retrieval.

Schema is idempotent (safe to re-run) and inserts are ON CONFLICT DO NOTHING, so an
interrupted ingest resumes without re-doing completed work.

Lexical retrieval uses Postgres full-text ranking (`ts_rank_cd` + `websearch_to_tsquery`)
as the free "BM25-style" arm — the RRF fusion of dense + lexical is what matters, and
Postgres FTS keeps the whole hybrid store in one system (ADR-002).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from graphscout.ingestion.models import Chunk, Paragraph


def connect(dsn: str) -> psycopg.Connection:
    conn = psycopg.connect(dsn)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def init_schema(conn: psycopg.Connection, dim: int) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS paragraphs (
            pid   TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            text  TEXT NOT NULL
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id    TEXT PRIMARY KEY,
            pid         TEXT NOT NULL REFERENCES paragraphs(pid),
            title       TEXT NOT NULL,
            section     TEXT,
            embed_text  TEXT NOT NULL,
            parent_text TEXT NOT NULL,
            ordinal     INT  NOT NULL,
            embedding   VECTOR({dim}) NOT NULL,
            tsv         TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', embed_text)) STORED
        )
        """
    )
    # HNSW for approximate cosine search (embeddings are normalized).
    conn.execute(
        "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks "
        "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv)")
    conn.commit()


def reset_article_schema(conn: psycopg.Connection, dim: int) -> None:
    """Recreate a self-contained chunks table for the full-article corpus.

    In the article model each chunk carries its own `parent_text` (its body), so the separate
    `paragraphs` parent table isn't needed and `pid` (the article id) is a plain column, not a
    FK. This DROPs the old paragraph-corpus tables — it's a full corpus rebuild."""
    conn.execute("DROP TABLE IF EXISTS chunks")
    conn.execute("DROP TABLE IF EXISTS paragraphs")
    conn.execute(
        f"""
        CREATE TABLE chunks (
            chunk_id    TEXT PRIMARY KEY,
            pid         TEXT NOT NULL,
            title       TEXT NOT NULL,
            section     TEXT,
            embed_text  TEXT NOT NULL,
            parent_text TEXT NOT NULL,
            ordinal     INT  NOT NULL,
            embedding   VECTOR({dim}) NOT NULL,
            tsv         TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', embed_text)) STORED
        )
        """
    )
    conn.execute(
        "CREATE INDEX chunks_embedding_hnsw ON chunks "
        "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
    )
    conn.execute("CREATE INDEX chunks_tsv_gin ON chunks USING gin (tsv)")
    conn.commit()


def upsert_paragraphs(conn: psycopg.Connection, paragraphs: Sequence[Paragraph]) -> None:
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO paragraphs (pid, title, text) VALUES (%s, %s, %s) "
            "ON CONFLICT (pid) DO NOTHING",
            [(p.pid, p.title, p.text) for p in paragraphs],
        )
    conn.commit()


def existing_chunk_count(conn: psycopg.Connection) -> int:
    row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
    return int(row[0]) if row else 0


def insert_chunks(
    conn: psycopg.Connection,
    chunks: Sequence[Chunk],
    embeddings: np.ndarray,
    batch_size: int = 1000,
) -> None:
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings length mismatch")
    rows = [
        (c.chunk_id, c.pid, c.title, c.section, c.embed_text, c.parent_text, c.ordinal, emb)
        for c, emb in zip(chunks, embeddings, strict=True)
    ]
    with conn.cursor() as cur:
        for start in range(0, len(rows), batch_size):
            cur.executemany(
                "INSERT INTO chunks "
                "(chunk_id, pid, title, section, embed_text, parent_text, ordinal, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (chunk_id) DO NOTHING",
                rows[start : start + batch_size],
            )
            conn.commit()
