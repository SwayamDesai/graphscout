"""Cross-encoder reranking (bge-reranker-base, local).

A bi-encoder (dense retrieval) scores query and passage independently; a cross-encoder
scores them jointly and is far more accurate, but too slow to run over the whole corpus.
So it reranks only the fused top-N candidates down to the final-k — the standard
retrieve-then-rerank pattern, and the highest-ROI retrieval upgrade, at $0 locally.
"""

from __future__ import annotations

from dataclasses import replace
from functools import cached_property

from graphscout.ingestion.embedder import _pick_device
from graphscout.retrieval.base import ScoredChunk


class Reranker:
    def __init__(self, model_name: str, device: str | None = None) -> None:
        self.model_name = model_name
        self._device = device or _pick_device()

    @cached_property
    def _model(self) -> object:
        from sentence_transformers import CrossEncoder

        return CrossEncoder(self.model_name, device=self._device)

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        pairs = [[query, c.text] for c in candidates]
        scores = self._model.predict(pairs)  # type: ignore[attr-defined]
        ranked = sorted(
            (
                replace(c, score=float(s), source="rerank")
                for c, s in zip(candidates, scores, strict=True)
            ),
            key=lambda c: c.score,
            reverse=True,
        )
        return ranked[:top_k]
