"""Live Neo4j + GDS Leiden integration test.

Exercises the real load -> Leiden -> read_communities path against a running Neo4j with the
Graph Data Science plugin. Skipped unless GRAPHSCOUT_NEO4J_IT=1 (so `make check`/CI stays
free and DB-independent); run it locally with the compose stack up:

    GRAPHSCOUT_NEO4J_IT=1 uv run pytest tests/test_graph_neo4j_integration.py

It wipes :Entity/:Community nodes, so only point it at the local dev database.
"""

import os

import pytest

from graphscout.config import settings
from graphscout.graph import neo4j_loader
from graphscout.graph.resolution import ResolvedEntity, ResolvedRelation

pytestmark = pytest.mark.skipif(
    os.environ.get("GRAPHSCOUT_NEO4J_IT") != "1",
    reason="set GRAPHSCOUT_NEO4J_IT=1 to run the live Neo4j integration test",
)


def _skip_if_populated(driver, *, threshold: int = 100) -> None:  # type: ignore[no-untyped-def]
    """These tests DETACH DELETE all :Entity nodes. Refuse to run against a populated graph (a
    real build) so a manual `GRAPHSCOUT_NEO4J_IT=1 pytest` can never nuke it — point at a
    throwaway Neo4j instead."""
    with driver.session() as s:
        n = s.run("MATCH (e:Entity) RETURN count(e) AS n").single()["n"]
    if n > threshold:
        pytest.skip(
            f"refusing to wipe a populated graph ({n} :Entity nodes). This IT DETACH DELETEs "
            "all entities — run it against a throwaway Neo4j, not your built dev graph."
        )


def _ent(eid: str, name: str, type_: str = "PERSON") -> ResolvedEntity:
    return ResolvedEntity(eid, name, type_, (name,), 1, ("c1",))


@pytest.fixture()
def driver():  # type: ignore[no-untyped-def]
    try:
        d = neo4j_loader.connect(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
        d.verify_connectivity()
    except Exception as exc:
        pytest.skip(f"Neo4j not reachable: {exc}")
    _skip_if_populated(d)  # never DETACH DELETE a real build
    with d.session() as s:
        s.run("MATCH (c:Community) DETACH DELETE c")
        s.run("MATCH (n:Entity) DETACH DELETE n")
    yield d
    with d.session() as s:
        s.run("MATCH (c:Community) DETACH DELETE c")
        s.run("MATCH (n:Entity) DETACH DELETE n")
    d.close()


def test_load_leiden_and_read_two_communities(driver) -> None:  # type: ignore[no-untyped-def]
    # Two tightly-connected triangles joined by one weak edge -> Leiden should find 2 groups.
    entities = [_ent(f"ent:{i}", f"E{i}") for i in range(6)]
    edges = [
        ("ent:0", "ent:1"),
        ("ent:1", "ent:2"),
        ("ent:2", "ent:0"),  # triangle A
        ("ent:3", "ent:4"),
        ("ent:4", "ent:5"),
        ("ent:5", "ent:3"),  # triangle B
        ("ent:2", "ent:3"),  # single bridge
    ]
    relations = [
        ResolvedRelation(s, "associated_with", o, count=1, chunk_ids=("c1",)) for s, o in edges
    ]

    neo4j_loader.init_constraints(driver)
    neo4j_loader.load_graph(driver, entities, relations)

    # Idempotent: loading again must not duplicate nodes.
    neo4j_loader.load_graph(driver, entities, relations)
    with driver.session() as s:
        n = s.run("MATCH (e:Entity) RETURN count(e) AS n").single()["n"]
    assert n == 6

    stats = neo4j_loader.run_leiden(driver)
    assert stats.node_count == 6
    assert stats.community_count == 2

    communities = neo4j_loader.read_communities(driver)
    assert len(communities) == 2
    assert sum(len(c.entities) for c in communities) == 6
    # each community's internal edges are its triangle (3 edges), bridge excluded
    assert all(len(c.relations) == 3 for c in communities)
