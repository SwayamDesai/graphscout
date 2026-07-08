"""The retrieval contract every backend implements.

This protocol is what makes the three eval arms (naive vector / graph / agentic)
config swaps instead of code forks, and what makes storage backends pluggable
(pgvector default; a Pinecone adapter can implement the same interface).
"""

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class ScoredChunk:
    """One retrieved unit of evidence. The chunk is the retrieval unit; `pid` is the id of
    its source document (article), shared across that article's chunks."""

    chunk_id: str
    pid: str  # source article/document id (an article contributes many chunks)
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
