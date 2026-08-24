"""Graph-expansion retrieval stage (arm 2's real graph step).

The multi-hop bottleneck (Phase 2) is that a later-hop gold paragraph is often *not* similar
to the question — vector search never surfaces it. The knowledge graph is exactly the bridge:
if a first-stage hit mentions entity X, and X is linked in the graph to entity Y, then the
chunks that attest Y are candidate evidence even though they don't match the query text.

This stage does that as a **fixed, one-shot** expansion (not the agentic loop): fuse
dense+lexical → take the top seeds → walk one graph hop from the entities those seeds attest →
pull in the chunks that attest the neighbor entities → rerank the *combined* pool so expanded
candidates compete for the final-k on cross-encoder relevance. Arm 2 is thus "graph RAG" in
the literal sense — the graph changes what's retrievable — while staying single-shot, which
isolates its lift from the agent's orchestration (arm 3).

Provenance chunk ids live on the graph nodes/edges (Phase 4), so the walk is a pure Cypher
lookup; the expanded chunk *text* is fetched from Postgres to build ScoredChunks for reranking.
"""

from __future__ import annotations

from typing import Any

import psycopg

from graphscout.retrieval.base import Retriever, ScoredChunk
from graphscout.retrieval.fusion import reciprocal_rank_fusion
from graphscout.retrieval.rerank import Reranker

# One-hop expansion from the entities attested in the top seeds to their neighbors' chunks.
# Bounded by $cap so a hub entity (e.g. a country with 200 edges) can't flood the pool.
_EXPAND = """
MATCH (e:Entity)-[:RELATED]-(nbr:Entity)
WHERE any(c IN e.chunk_ids WHERE c IN $seeds)
UNWIND nbr.chunk_ids AS cid
WITH DISTINCT cid
WHERE NOT cid IN $seeds
RETURN cid
LIMIT $cap
"""

_FETCH = """
SELECT chunk_id, pid, title, parent_text
FROM chunks
WHERE chunk_id = ANY(%s)
"""


class GraphExpandRetriever:
    """dense+lexical → RRF → graph-expand the top seeds → rerank the combined pool."""

    def __init__(
        self,
        dense: Retriever,
        lexical: Retriever,
        reranker: Reranker | None,
        driver: Any,
        conn: psycopg.Connection,
        *,
        first_stage_k: int = 50,
        rrf_k: int = 60,
        seed_chunks: int = 8,
        expand_cap: int = 40,
        graph_reserve: int = 2,
        final_k: int = 8,
    ) -> None:
        self._dense = dense
        self._lexical = lexical
        self._reranker = reranker
        self._driver = driver
        self._conn = conn
        self._first_stage_k = first_stage_k
        self._rrf_k = rrf_k
        self._seed_chunks = seed_chunks
        self._expand_cap = expand_cap
        self._graph_reserve = graph_reserve
        self._final_k = final_k  # the scoring/context cutoff; reserved graph slots land inside it

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        width = max(self._first_stage_k, k)
        dense_hits = self._dense.retrieve(query, width)
        lexical_hits = self._lexical.retrieve(query, width)
        fused = reciprocal_rank_fusion([dense_hits, lexical_hits], k=self._rrf_k)[:width]

        have = {c.chunk_id for c in fused}
        seeds = [c.chunk_id for c in fused[: self._seed_chunks]]
        expanded = self._expand(seeds, have)  # graph-reachable chunks, disjoint from `fused`

        if self._reranker is None:
            top_vector = fused
            top_graph = expanded
        else:
            top_vector = self._reranker.rerank(query, fused, len(fused))
            top_graph = self._reranker.rerank(query, expanded, len(expanded)) if expanded else []
        return self._interleave(top_vector, top_graph, k)

    def _interleave(
        self, vector: list[ScoredChunk], graph: list[ScoredChunk], k: int
    ) -> list[ScoredChunk]:
        """Place up to `graph_reserve` graph-derived chunks *inside the top `final_k`*, ahead of
        the vector tail. A cross-encoder scores by query similarity, but multi-hop evidence is
        query-*dissimilar* by construction, so reranking one combined pool buries it. Reserving
        slots within the scored window is what makes arm 2 actually use the graph — the reserve
        count is the knob for how much we trust the graph vs. similarity. (Disjoint by
        construction: `expanded` excludes anything already in `fused`.)"""
        reserve = min(self._graph_reserve, len(graph), self._final_k)
        if reserve == 0:
            return vector[:k]
        head = self._final_k - reserve  # vector hits guaranteed above the reserved graph slots
        merged = vector[:head] + graph[:reserve] + vector[head:]
        return merged[:k]

    # --- graph walk + chunk fetch ---------------------------------------------------------
    def _expand(self, seeds: list[str], have: set[str]) -> list[ScoredChunk]:
        if not seeds:
            return []
        with self._driver.session() as session:
            rows = session.run(_EXPAND, seeds=seeds, cap=self._expand_cap)
            new_ids = [r["cid"] for r in rows if r["cid"] not in have]
        return self._fetch_chunks(new_ids) if new_ids else []

    def _fetch_chunks(self, chunk_ids: list[str]) -> list[ScoredChunk]:
        rows = self._conn.execute(_FETCH, (chunk_ids,)).fetchall()
        # Neutral pre-rerank score: these entered via the graph, not similarity, so we let the
        # cross-encoder decide their final rank rather than seeding a lexical/dense score.
        return [
            ScoredChunk(
                chunk_id=r[0], pid=r[1], title=r[2], text=r[3], score=0.0, source="graph_expand"
            )
            for r in rows
        ]

    def close(self) -> None:
        """Close the Neo4j driver (the harness calls this after retrieval)."""
        self._driver.close()
