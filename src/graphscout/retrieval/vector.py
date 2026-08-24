"""Dense retriever over pgvector (HNSW, cosine).

Queries are embedded with the BGE query instruction (asymmetric retrieval); passages
were embedded at index time with their title/section context. `hnsw.ef_search` is set
per-connection to trade recall for latency.
"""

from __future__ import annotations

from typing import Any, Protocol

import psycopg

from graphscout.retrieval.base import ScoredChunk

_SQL = """
SELECT chunk_id, pid, title, parent_text, 1 - (embedding <=> %s::vector) AS score
FROM chunks
ORDER BY embedding <=> %s::vector
LIMIT %s
"""


class QueryEmbedder(Protocol):
    """Just the query-encoding surface DenseRetriever needs — so a lock-guarded wrapper can be
    injected for thread-safe concurrent retrieval without depending on the concrete Embedder."""

    def encode_query(self, query: str) -> Any: ...


class DenseRetriever:
    def __init__(
        self, conn: psycopg.Connection, embedder: QueryEmbedder, ef_search: int = 100
    ) -> None:
        self._conn = conn
        self._embedder = embedder
        # SET does not accept bind parameters; int() makes the interpolation injection-safe.
        self._conn.execute(f"SET hnsw.ef_search = {int(ef_search)}")

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        vec = self._embedder.encode_query(query)
        rows = self._conn.execute(_SQL, (vec, vec, k)).fetchall()
        return [
            ScoredChunk(
                chunk_id=r[0], pid=r[1], title=r[2], text=r[3], score=float(r[4]), source="dense"
            )
            for r in rows
        ]
