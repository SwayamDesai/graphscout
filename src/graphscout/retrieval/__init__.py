"""Retrieval backends. All arms implement the same Retriever protocol (see base.py)."""

from graphscout.retrieval.base import Retriever, ScoredChunk, dedup_to_paragraphs
from graphscout.retrieval.fusion import reciprocal_rank_fusion
from graphscout.retrieval.hybrid import HybridRetriever
from graphscout.retrieval.lexical import LexicalRetriever
from graphscout.retrieval.rerank import Reranker
from graphscout.retrieval.vector import DenseRetriever

__all__ = [
    "DenseRetriever",
    "HybridRetriever",
    "LexicalRetriever",
    "Reranker",
    "Retriever",
    "ScoredChunk",
    "dedup_to_paragraphs",
    "reciprocal_rank_fusion",
]
