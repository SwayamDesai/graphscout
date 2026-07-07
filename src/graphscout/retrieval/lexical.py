"""Lexical retriever over Postgres full-text search (BM25-style ranking).

Catches exact strings dense embeddings blur — entity names, dates, numeric ids — which
multi-hop questions hinge on. `websearch_to_tsquery` tolerates arbitrary user phrasing;
`ts_rank_cd` is a cover-density rank. Fused with dense via RRF (see fusion.py).
"""

from __future__ import annotations

import psycopg

from graphscout.retrieval.base import ScoredChunk

_SQL = """
SELECT chunk_id, pid, title, parent_text,
       ts_rank_cd(tsv, websearch_to_tsquery('english', %s)) AS score
FROM chunks
WHERE tsv @@ websearch_to_tsquery('english', %s)
ORDER BY score DESC
LIMIT %s
"""


class LexicalRetriever:
    def __init__(self, conn: psycopg.Connection) -> None:
        self._conn = conn

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        rows = self._conn.execute(_SQL, (query, query, k)).fetchall()
        return [
            ScoredChunk(
                chunk_id=r[0], pid=r[1], title=r[2], text=r[3], score=float(r[4]), source="lexical"
            )
            for r in rows
        ]
