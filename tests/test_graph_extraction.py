"""Packing, prompt assembly, and defensive parsing for entity/relation extraction."""

import json

from graphscout.graph.extraction import (
    ChunkRow,
    build_extraction_request,
    build_requests,
    build_system_prompt,
    find_truncated,
    format_pack,
    order_gold_first,
    order_neutral_sample,
    pack_chunks,
    parse_extraction,
    repair_truncated,
)
from graphscout.graph.schema import ENTITY_TYPES, RELATION_PREDICATES
from graphscout.llm.client import LLMRequest, LLMResult


def _row(cid: str, text: str = "some text", title: str = "T") -> ChunkRow:
    return ChunkRow(chunk_id=cid, title=title, text=text)


def test_pack_respects_pack_size() -> None:
    rows = [_row(f"c{i}") for i in range(25)]
    packs = list(pack_chunks(rows, pack_size=10, token_budget=10_000))
    assert [len(p) for p in packs] == [10, 10, 5]


def test_pack_cuts_early_on_token_budget() -> None:
    rows = [_row(f"c{i}", text="word " * 100) for i in range(10)]  # ~133 tokens each
    packs = list(pack_chunks(rows, pack_size=10, token_budget=300))
    assert all(len(p) <= 2 for p in packs)  # budget forces small packs
    assert sum(len(p) for p in packs) == 10  # nothing dropped


def test_oversized_single_chunk_ships_alone() -> None:
    rows = [_row("big", text="word " * 10_000)]
    packs = list(pack_chunks(rows, pack_size=10, token_budget=100))
    assert packs == [[rows[0]]]  # never dropped, even over budget


def test_system_prompt_lists_every_type_and_predicate() -> None:
    system, digest = build_system_prompt()
    assert len(digest) == 16
    for t in ENTITY_TYPES:
        assert f"`{t}`" in system
    for p in RELATION_PREDICATES:
        assert f"`{p}`" in system


def test_format_pack_tags_chunk_ids() -> None:
    packed = format_pack([_row("c1"), _row("c2")])
    assert "[chunk_id: c1]" in packed and "[chunk_id: c2]" in packed


def test_order_gold_first_prioritizes_and_caps() -> None:
    rows = [
        _row("c1", title="Distractor"),
        _row("c2", title="GoldArticle"),
        _row("c3", title="Distractor"),
        _row("c4", title="GoldArticle"),
    ]
    ordered = order_gold_first(rows, {"GoldArticle"})
    # every gold-article chunk comes first, input order preserved within each group
    assert [r.chunk_id for r in ordered] == ["c2", "c4", "c1", "c3"]
    # a cap keeps 100% of gold coverage before any distractor
    capped = order_gold_first(rows, {"GoldArticle"}, max_chunks=3)
    assert [r.chunk_id for r in capped] == ["c2", "c4", "c1"]


def test_order_gold_first_no_cap_returns_all() -> None:
    rows = [_row("c1", title="A"), _row("c2", title="B")]
    assert len(order_gold_first(rows, set())) == 2  # no priority titles -> original order


def test_order_neutral_sample_ignores_gold_titles() -> None:
    rows = [
        _row("c1", title="GoldArticle"),
        _row("c2", title="Distractor"),
        _row("c3", title="GoldArticle"),
        _row("c4", title="Distractor"),
    ]
    ordered = order_neutral_sample(rows, seed="s", max_chunks=3)
    reversed_titles = [
        _row("c1", title="Distractor"),
        _row("c2", title="GoldArticle"),
        _row("c3", title="Distractor"),
        _row("c4", title="GoldArticle"),
    ]
    reordered = order_neutral_sample(reversed_titles, seed="s", max_chunks=3)

    assert [r.chunk_id for r in ordered] == [r.chunk_id for r in reordered]
    assert [r.title for r in ordered] != ["GoldArticle", "GoldArticle", "Distractor"]


def test_order_neutral_sample_is_seeded_and_deterministic() -> None:
    rows = [_row(f"c{i}") for i in range(20)]

    first = order_neutral_sample(rows, seed="a", max_chunks=5)
    again = order_neutral_sample(list(reversed(rows)), seed="a", max_chunks=5)
    other_seed = order_neutral_sample(rows, seed="b", max_chunks=5)

    assert [r.chunk_id for r in first] == [r.chunk_id for r in again]
    assert [r.chunk_id for r in first] != [r.chunk_id for r in rows[:5]]
    assert [r.chunk_id for r in first] != [r.chunk_id for r in other_seed]


def test_request_carries_chunk_ids_in_metadata() -> None:
    # Provenance rides on metadata (not scraped from the prompt) and stays out of the cache key.
    req = build_extraction_request([_row("c1"), _row("c2")], model="m", system="s")
    assert req.metadata["chunk_ids"] == ["c1", "c2"]


def test_custom_id_matches_batches_api_pattern() -> None:
    # The Batches API requires custom_id ^[a-zA-Z0-9_-]{1,64}$. Chunk ids contain ':'/'#',
    # so the id must be sanitized — regression guard for the 400 that raw ids caused.
    import re

    pattern = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
    rows = [_row("goldfb:abc123"), _row("art#42:7")]  # colons and hashes, as real ids have
    reqs = build_requests(rows, model="m", system="s", pack_size=1)
    assert reqs and all(pattern.match(r.custom_id) for r in reqs)
    assert len({r.custom_id for r in reqs}) == len(reqs)  # unique per pack


def test_parse_extraction_happy_path() -> None:
    payload = json.dumps(
        {
            "chunks": [
                {
                    "chunk_id": "c1",
                    "entities": [
                        {"name": "Ada Lovelace", "type": "PERSON"},
                        {"name": "London", "type": "LOCATION"},
                    ],
                    "relations": [
                        {"subject": "Ada Lovelace", "predicate": "born_in", "object": "London"}
                    ],
                }
            ]
        }
    )
    out = parse_extraction(payload, valid_chunk_ids={"c1"})
    assert len(out) == 1
    assert len(out[0].entities) == 2
    assert out[0].relations[0].predicate == "born_in"


def test_parse_drops_bad_rows() -> None:
    payload = json.dumps(
        {
            "chunks": [
                {
                    "chunk_id": "c1",
                    "entities": [
                        {"name": "X", "type": "NOT_A_TYPE"},  # dropped: unknown type
                        {"name": "Y", "type": "PERSON"},
                        {"name": "Z", "type": "LOCATION"},
                    ],
                    "relations": [
                        {"subject": "Y", "predicate": "born_in", "object": "Q"},  # Q missing
                        {"subject": "Y", "predicate": "bogus", "object": "Z"},  # bad predicate
                        {"subject": "Y", "predicate": "born_in", "object": "Z"},  # kept
                    ],
                },
                {"chunk_id": "not_in_pack", "entities": [], "relations": []},  # ignored
            ]
        }
    )
    out = parse_extraction(payload, valid_chunk_ids={"c1"})
    assert len(out) == 1
    assert {e.name for e in out[0].entities} == {"Y", "Z"}
    assert len(out[0].relations) == 1
    assert out[0].relations[0].object == "Z"


def test_parse_drops_mistyped_edge() -> None:
    # born_in requires PERSON -> LOCATION; an ORGANIZATION subject is dropped (ADR-008 typing).
    payload = json.dumps(
        {
            "chunks": [
                {
                    "chunk_id": "c1",
                    "entities": [
                        {"name": "Acme Corp", "type": "ORGANIZATION"},
                        {"name": "Berlin", "type": "LOCATION"},
                    ],
                    "relations": [
                        {"subject": "Acme Corp", "predicate": "born_in", "object": "Berlin"}
                    ],
                }
            ]
        }
    )
    out = parse_extraction(payload, valid_chunk_ids={"c1"})
    assert out[0].relations == ()  # mistyped -> dropped


def test_parse_malformed_json_is_empty_not_raised() -> None:
    # A truncated / invalid response must not raise (one bad pack can't kill the batch).
    assert parse_extraction('{"chunks": [{"chunk_id": "c1", "entit', valid_chunk_ids={"c1"}) == []
    assert parse_extraction("[1, 2, 3]", valid_chunk_ids={"c1"}) == []  # non-object top level


def test_parse_empty_text_is_empty() -> None:
    assert parse_extraction("", valid_chunk_ids={"c1"}) == []
    assert parse_extraction("   ", valid_chunk_ids={"c1"}) == []


# --- truncation repair --------------------------------------------------------------------
class _FakeClient:
    """Minimal cache-backed stand-in for LLMClient: seeded with per-custom_id cached results;
    complete() returns a scripted repair response and records the calls."""

    def __init__(self, cache: dict[str, LLMResult], repair: dict[str, LLMResult]) -> None:
        self._cache = cache  # keyed by custom_id
        self._repair = repair
        self.completed: list[str] = []

    def cached(self, req: LLMRequest) -> LLMResult | None:
        return self._cache.get(req.custom_id)

    def complete(self, req: LLMRequest) -> LLMResult:
        self.completed.append(req.custom_id)
        return self._repair[req.custom_id]

    def store(self, req: LLMRequest, result: LLMResult) -> None:
        self._cache[req.custom_id] = result


def _res(text: str, stop: str) -> LLMResult:
    return LLMResult(
        text=text, input_tokens=1, output_tokens=1, model="m", cached=True, stop_reason=stop
    )


def _req(cid: str) -> LLMRequest:
    return LLMRequest(custom_id=cid, messages=[], max_tokens=8192, metadata={"chunk_ids": [cid]})


def test_find_truncated_only_flags_max_tokens() -> None:
    client = _FakeClient(
        {"a": _res("{}", "end_turn"), "b": _res("{trunc", "max_tokens")}, repair={}
    )
    reqs = [_req("a"), _req("b")]
    assert [r.custom_id for r in find_truncated(client, reqs)] == ["b"]


def test_repair_overwrites_truncated_entry_and_is_idempotent() -> None:
    good = _res('{"chunks": []}', "end_turn")
    client = _FakeClient({"b": _res("{trunc", "max_tokens")}, repair={"b": good})
    reqs = [_req("a"), _req("b")]  # 'a' not cached at all; 'b' truncated
    n = repair_truncated(client, reqs)
    assert n == 1
    assert client.completed == ["b"]  # only the truncated one was re-issued
    assert client.cached(_req("b")).stop_reason == "end_turn"  # overwritten with the good result
    # second pass: nothing left truncated -> no spend
    assert repair_truncated(client, reqs) == 0


def test_repair_leaves_still_truncated_pack() -> None:
    client = _FakeClient(
        {"b": _res("{trunc", "max_tokens")}, repair={"b": _res("{still", "max_tokens")}
    )
    assert repair_truncated(client, [_req("b")]) == 0
    assert client.cached(_req("b")).stop_reason == "max_tokens"  # untouched
