"""Answer formatting + parsing (pure, no LLM)."""

from graphscout.evals.answer import format_context, parse_answer
from graphscout.retrieval.base import ScoredChunk


def test_format_context_tags_chunk_ids() -> None:
    # Chunk-level corpus: context tags by chunk_id (an article contributes several chunks).
    chunks = [
        ScoredChunk(chunk_id="c1", pid="p1", title="Green", text="A band.", score=1.0),
        ScoredChunk(chunk_id="c2", pid="p2", title="Hillage", text="A person.", score=0.9),
    ]
    ctx = format_context(chunks)
    assert "[c1] Green: A band." in ctx
    assert "[c2] Hillage: A person." in ctx


def test_parse_answer_valid_json() -> None:
    out = parse_answer('{"answer": "Paris", "cited_chunk_ids": ["c1:0"], "sufficient": true}')
    assert out.answer == "Paris"
    assert out.cited_chunk_ids == ["c1:0"]
    assert out.sufficient is True


def test_parse_answer_empty_is_insufficient() -> None:
    # A refused / empty response degrades gracefully instead of raising.
    out = parse_answer("")
    assert out.answer == ""
    assert out.sufficient is False
    assert out.cited_chunk_ids == []


def test_parse_answer_malformed_json_is_insufficient_not_raised() -> None:
    # A response truncated at max_tokens is partial JSON; one bad row must not crash the eval.
    truncated = '{"answer": "Robert Zeme'
    out = parse_answer(truncated)
    assert out.answer == "" and out.cited_chunk_ids == [] and out.sufficient is False
    # non-object top-level JSON is also handled
    assert parse_answer("[1, 2, 3]").sufficient is False
