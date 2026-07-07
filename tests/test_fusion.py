"""RRF fusion behavior."""

from graphscout.retrieval.base import ScoredChunk
from graphscout.retrieval.fusion import reciprocal_rank_fusion


def _c(cid: str) -> ScoredChunk:
    return ScoredChunk(chunk_id=cid, pid=cid, title="t", text="x", score=0.0)


def test_agreement_ranks_first() -> None:
    # A chunk ranked highly in both lists should win.
    dense = [_c("a"), _c("b"), _c("c")]
    lexical = [_c("a"), _c("d"), _c("b")]
    fused = reciprocal_rank_fusion([dense, lexical], k=60)
    assert fused[0].chunk_id == "a"
    assert fused[0].source == "rrf"


def test_union_of_candidates() -> None:
    fused = reciprocal_rank_fusion([[_c("a")], [_c("b")]], k=60)
    assert {c.chunk_id for c in fused} == {"a", "b"}


def test_scores_descending() -> None:
    dense = [_c("a"), _c("b"), _c("c")]
    lexical = [_c("c"), _c("b"), _c("a")]
    fused = reciprocal_rank_fusion([dense, lexical])
    scores = [c.score for c in fused]
    assert scores == sorted(scores, reverse=True)


def test_empty_lists() -> None:
    assert reciprocal_rank_fusion([[], []]) == []
