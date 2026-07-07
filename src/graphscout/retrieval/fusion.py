"""Reciprocal Rank Fusion (RRF).

RRF combines ranked lists without tuning: a document's fused score is the sum over lists
of 1/(k + rank), rank being 1-based within each list. It is robust because it uses ranks,
not raw scores, so dense cosine similarities and lexical ts_rank values (different scales)
combine cleanly. k=60 is the standard constant from the original RRF paper.
"""

from __future__ import annotations

from dataclasses import replace

from graphscout.retrieval.base import ScoredChunk


def reciprocal_rank_fusion(ranked_lists: list[list[ScoredChunk]], k: int = 60) -> list[ScoredChunk]:
    """Fuse ranked lists by chunk_id. Returned chunks carry the RRF score and source='rrf',
    sorted descending. The chunk payload (title/text/pid) is taken from its first occurrence."""
    scores: dict[str, float] = {}
    payload: dict[str, ScoredChunk] = {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            payload.setdefault(chunk.chunk_id, chunk)
    fused = [
        replace(payload[cid], score=score, source="rrf")
        for cid, score in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    ]
    return fused
