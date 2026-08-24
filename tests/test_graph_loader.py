"""Pure Cypher-parameter builders and community formatting (no live database)."""

from graphscout.graph.neo4j_loader import (
    Community,
    entity_params,
    relation_params,
)
from graphscout.graph.resolution import ResolvedEntity, ResolvedRelation
from graphscout.graph.summaries import (
    format_community,
    summarizable,
    summary_params,
)


def _ent(eid: str, name: str, mc: int = 1, type_: str = "PERSON") -> ResolvedEntity:
    return ResolvedEntity(
        entity_id=eid, name=name, type=type_, aliases=(name,), mention_count=mc, chunk_ids=("c1",)
    )


def test_entity_params_shape() -> None:
    rows = entity_params([_ent("ent:1", "The Ada Lovelace")])
    assert rows[0]["entity_id"] == "ent:1"
    assert rows[0]["aliases"] == ["The Ada Lovelace"]  # tuple -> list for the driver
    # norm_name is the query-time linking key: lowercased, leading article dropped.
    assert rows[0]["norm_name"] == "ada lovelace"


def test_relation_params_shape() -> None:
    rel = ResolvedRelation("ent:1", "born_in", "ent:2", count=3, chunk_ids=("c1", "c2"))
    rows = relation_params([rel])
    assert rows[0] == {
        "subject_id": "ent:1",
        "predicate": "born_in",
        "object_id": "ent:2",
        "count": 3,
        "chunk_ids": ["c1", "c2"],
    }


def test_summarizable_filters_tiny_communities() -> None:
    big = Community(1, (_ent("a", "A"), _ent("b", "B")), ())
    lone = Community(2, (_ent("c", "C"),), ())
    assert [c.community_id for c in summarizable([big, lone])] == [1]


def test_format_community_caps_and_filters_relations() -> None:
    # 45 entities -> capped to 40; a relation to a dropped entity is not rendered.
    ents = tuple(_ent(f"e{i}", f"E{i}", mc=100 - i) for i in range(45))
    # relation between two kept (high-mention) entities, and one to a dropped tail entity
    rels = (
        ResolvedRelation("e0", "sibling_of", "e1", count=5, chunk_ids=("c1",)),
        ResolvedRelation("e0", "sibling_of", "e44", count=5, chunk_ids=("c1",)),
    )
    comm = Community(1, ents, rels)
    text = format_community(comm)
    assert "45 total, showing 40" in text
    assert "E0 sibling_of E1" in text  # both kept
    assert "E44" not in text  # dropped by the entity cap -> its edge is filtered


def test_summary_custom_id_matches_batches_api_pattern() -> None:
    import re

    from graphscout.graph.summaries import build_summary_request

    comm = Community(123, (_ent("a", "A"), _ent("b", "B")), ())
    req = build_summary_request(comm, model="m", system="s")
    assert re.match(r"^[a-zA-Z0-9_-]{1,64}$", req.custom_id)


def test_summary_params_one_row_per_entity() -> None:
    from graphscout.graph.summaries import CommunitySummary

    s = CommunitySummary(community_id=7, summary="blurb", size=2, entity_ids=("a", "b"))
    rows = summary_params([s])
    assert len(rows) == 2
    assert {r["entity_id"] for r in rows} == {"a", "b"}
    assert all(r["community_id"] == 7 and r["summary"] == "blurb" for r in rows)
