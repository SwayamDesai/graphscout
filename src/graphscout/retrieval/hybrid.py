"""Composable hybrid retriever: dense + lexical -> RRF -> (dedup to paragraphs) -> rerank.

Stages are toggleable so the eval arms are configuration, not forks:
- baseline arm uses DenseRetriever directly (dense-only, single stage);
- graph arm uses this with rerank on (and Phase 4 adds a graph-expansion stage).

Ablations in Phase 2 (dense-only vs hybrid vs hybrid+rerank) are just three settings here.
"""

from __future__ import annotations

from graphscout.retrieval.base import Retriever, ScoredChunk, dedup_to_paragraphs
from graphscout.retrieval.fusion import reciprocal_rank_fusion
from graphscout.retrieval.rerank import Reranker


class HybridRetriever:
    def __init__(
        self,
        dense: Retriever,
        lexical: Retriever,
        reranker: Reranker | None = None,
        first_stage_k: int = 50,
        rrf_k: int = 60,
    ) -> None:
        self._dense = dense
        self._lexical = lexical
        self._reranker = reranker
        self._first_stage_k = first_stage_k
        self._rrf_k = rrf_k

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        dense_hits = self._dense.retrieve(query, self._first_stage_k)
        lexical_hits = self._lexical.retrieve(query, self._first_stage_k)
        fused = reciprocal_rank_fusion([dense_hits, lexical_hits], k=self._rrf_k)
        paragraphs = dedup_to_paragraphs(fused)

        if self._reranker is None:
            return paragraphs[:k]
        # Rerank the fused candidate pool, then take the final-k.
        return self._reranker.rerank(query, paragraphs[: self._first_stage_k], k)
