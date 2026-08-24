"""Entity resolution: the three merge tiers, the over-merge guard, and relation aggregation."""

import numpy as np

from graphscout.graph.extraction import ChunkExtraction, Entity, Relation
from graphscout.graph.resolution import normalize_name, resolve


def _chunk(
    cid: str, entities: list[Entity], relations: list[Relation] | None = None
) -> ChunkExtraction:
    return ChunkExtraction(chunk_id=cid, entities=tuple(entities), relations=tuple(relations or ()))


def _names(result) -> set[str]:  # type: ignore[no-untyped-def]
    return {e.name for e in result.entities}


def test_normalize_name() -> None:
    assert normalize_name("The Beatles") == "beatles"
    assert normalize_name("  United  States!  ") == "united states"
    assert normalize_name("U.S.A.") == "u s a"


def test_normalized_exact_merge() -> None:
    ext = [
        _chunk("c1", [Entity("The Beatles", "ORGANIZATION")]),
        _chunk("c2", [Entity("Beatles", "ORGANIZATION")]),
    ]
    result = resolve(ext)
    assert len(result.entities) == 1
    e = result.entities[0]
    assert e.mention_count == 2
    assert set(e.aliases) == {"The Beatles", "Beatles"}
    assert e.chunk_ids == ("c1", "c2")


def test_acronym_merge() -> None:
    ext = [
        _chunk("c1", [Entity("United States of America", "LOCATION")]),
        _chunk("c2", [Entity("USA", "LOCATION")]),
    ]
    result = resolve(ext)
    assert len(result.entities) == 1


def test_unambiguous_containment_merge() -> None:
    ext = [
        _chunk("c1", [Entity("Barack Obama", "PERSON")]),
        _chunk("c2", [Entity("Obama", "PERSON")]),
    ]
    result = resolve(ext)
    assert len(result.entities) == 1
    assert result.entities[0].name == "Barack Obama"  # fuller form wins as canonical


def test_ambiguous_containment_is_not_merged() -> None:
    # "Bush" is contained in two longer names -> ambiguous -> nothing merges (the classic
    # transitive-over-merge guard: George and Laura must NOT become one node).
    ext = [
        _chunk("c1", [Entity("George Bush", "PERSON")]),
        _chunk("c2", [Entity("Laura Bush", "PERSON")]),
        _chunk("c3", [Entity("Bush", "PERSON")]),
    ]
    result = resolve(ext)
    assert len(result.entities) == 3


def test_type_scoping_prevents_cross_type_merge() -> None:
    ext = [
        _chunk("c1", [Entity("Washington", "PERSON")]),
        _chunk("c2", [Entity("Washington", "LOCATION")]),
    ]
    result = resolve(ext)
    assert len(result.entities) == 2  # same string, different type -> two nodes


def _embed_fn(vectors: dict[str, list[float]]):  # type: ignore[no-untyped-def]
    def fn(names: list[str]) -> np.ndarray:
        arr = np.array([vectors[n] for n in names], dtype=np.float32)
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)

    return fn


def test_embedding_fallback_merges_close_pair() -> None:
    # Two spelling variants: high cosine AND high char similarity -> merge.
    ext = [
        _chunk("c1", [Entity("organisation", "ORGANIZATION")]),
        _chunk("c2", [Entity("organization", "ORGANIZATION")]),
    ]
    embed = _embed_fn({"organisation": [1.0, 0.0], "organization": [0.99, 0.01]})
    result = resolve(ext, embed_fn=embed, sim_threshold=0.9, char_gate=0.6)
    assert len(result.entities) == 1


def test_embedding_fallback_char_gate_rejects_distinct() -> None:
    # Two names that share a prefix (same block) and embed identically, but are distinct
    # entities. The char-similarity gate — not blocking — is what must keep them apart.
    ext = [
        _chunk("c1", [Entity("Alexandria", "LOCATION")]),
        _chunk("c2", [Entity("Alexander", "LOCATION")]),
    ]
    embed = _embed_fn({"Alexandria": [1.0, 0.0], "Alexander": [1.0, 0.0]})  # cosine 1.0
    # A very high char gate rejects them...
    strict = resolve(ext, embed_fn=embed, sim_threshold=0.0, char_gate=0.99)
    assert len(strict.entities) == 2
    # ...and dropping the gate lets the (forced) cosine merge them — proving the gate, not
    # blocking, did the rejecting above (both share the "alex" prefix block).
    loose = resolve(ext, embed_fn=embed, sim_threshold=0.0, char_gate=0.0)
    assert len(loose.entities) == 1


def test_default_char_gate_rejects_adr_named_pairs() -> None:
    # Locks the SHIPPED defaults (sim=0.90, char=0.60): the ADR's "must not merge" examples
    # share a prefix block and are forced to cosine 1.0 here, so only the default char gate
    # stands between them. Empirically these distinct entities also embed well below 0.90
    # (New York/New Jersey ~0.81, United States/United Kingdom ~0.68), so the gate has margin.
    for a, b in [("New York", "New Jersey"), ("United States", "United Kingdom")]:
        ext = [
            _chunk("c1", [Entity(a, "LOCATION")]),
            _chunk("c2", [Entity(b, "LOCATION")]),
        ]
        embed = _embed_fn({a: [1.0, 0.0], b: [1.0, 0.0]})  # worst case: cosine 1.0
        result = resolve(ext, embed_fn=embed)  # DEFAULT thresholds
        assert len(result.entities) == 2, f"{a}/{b} must not merge at default gate"


def test_relations_resolve_and_aggregate() -> None:
    ext = [
        _chunk(
            "c1",
            [Entity("Barack Obama", "PERSON"), Entity("Honolulu", "LOCATION")],
            [Relation("Barack Obama", "born_in", "Honolulu")],
        ),
        _chunk(
            "c2",
            [Entity("Obama", "PERSON"), Entity("Honolulu", "LOCATION")],
            [Relation("Obama", "born_in", "Honolulu")],
        ),
    ]
    result = resolve(ext)
    assert len(result.entities) == 2  # Obama merged
    assert len(result.relations) == 1  # the two born_in edges collapse to one
    rel = result.relations[0]
    assert rel.predicate == "born_in" and rel.count == 2
    assert set(rel.chunk_ids) == {"c1", "c2"}


def test_self_loop_dropped_after_merge() -> None:
    # If both endpoints resolve to the same node, the edge is dropped.
    ext = [
        _chunk(
            "c1",
            [Entity("Barack Obama", "PERSON"), Entity("Obama", "PERSON")],
            [Relation("Barack Obama", "sibling_of", "Obama")],
        )
    ]
    result = resolve(ext)
    assert len(result.entities) == 1
    assert result.relations == ()


def test_determinism_independent_of_input_order() -> None:
    a = [
        _chunk("c1", [Entity("Ada Lovelace", "PERSON")]),
        _chunk("c2", [Entity("London", "LOCATION")]),
    ]
    b = list(reversed(a))
    ra, rb = resolve(a), resolve(b)
    assert [e.entity_id for e in ra.entities] == [e.entity_id for e in rb.entities]
