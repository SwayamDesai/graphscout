"""The retrieval contract every backend implements.

This protocol is what makes the three eval arms (naive vector / graph / agentic)
config swaps instead of code forks, and what makes storage backends pluggable
(pgvector default; a Pinecone adapter can implement the same interface).
"""

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class ScoredChunk:
    """One retrieved unit of evidence, traceable back to its source paragraph."""

    chunk_id: str
    pid: str  # parent paragraph id (recall and small-to-big context are paragraph-level)
    title: str
    text: str
    score: float
    # Provenance for eval + observability: which stage produced this candidate
    # (e.g. "dense", "bm25", "rrf", "rerank", "graph_path").
    source: str = "unknown"
    metadata: dict[str, str] = field(default_factory=dict)


class Retriever(Protocol):
    """Uniform interface over vector, hybrid, and graph retrieval."""

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]: ...


def dedup_to_paragraphs(chunks: list[ScoredChunk]) -> list[ScoredChunk]:
    """Collapse chunk-level hits to paragraph level, keeping each paragraph's best-ranked
    chunk. Recall/MRR are scored against gold *paragraphs*, and small-to-big feeds the
    parent paragraph to the LLM — so both the metric and the context operate on paragraphs.
    Input order is treated as rank order; output preserves first (best) appearance.
    """
    seen: dict[str, ScoredChunk] = {}
    for c in chunks:
        if c.pid not in seen:
            seen[c.pid] = c
    return list(seen.values())
