"""Live-Neo4j integration test for the Phase 5 graph tools. Loads a tiny hand-built graph via
the real loader (so norm_name + indexes are exercised) and drives link/neighbors/path/community
end to end. Skipped unless GRAPHSCOUT_NEO4J_IT=1, same as the loader integration test.

    GRAPHSCOUT_NEO4J_IT=1 uv run pytest tests/test_agent_graph_tools_integration.py

Wipes :Entity/:Community — point only at the local dev database.
"""

import os

import pytest

from graphscout.agent.graph_tools import GraphTools, render_path
from graphscout.config import settings
from graphscout.graph import neo4j_loader
from graphscout.graph.resolution import ResolvedEntity, ResolvedRelation

pytestmark = pytest.mark.skipif(
    os.environ.get("GRAPHSCOUT_NEO4J_IT") != "1",
    reason="set GRAPHSCOUT_NEO4J_IT=1 to run the live Neo4j integration test",
)


def _skip_if_populated(driver, *, threshold: int = 100) -> None:  # type: ignore[no-untyped-def]
    """Refuse to run against a populated graph — this IT DETACH DELETEs all :Entity nodes, so a
    manual run must never target a real build. Point at a throwaway Neo4j instead."""
    with driver.session() as s:
        n = s.run("MATCH (e:Entity) RETURN count(e) AS n").single()["n"]
    if n > threshold:
        pytest.skip(
            f"refusing to wipe a populated graph ({n} :Entity nodes). This IT DETACH DELETEs "
            "all entities — run it against a throwaway Neo4j, not your built dev graph."
        )


def _ent(eid: str, name: str, type_: str = "LOCATION") -> ResolvedEntity:
    return ResolvedEntity(eid, name, type_, (name,), 3, ("c1",))


@pytest.fixture()
def tools():  # type: ignore[no-untyped-def]
    try:
        driver = neo4j_loader.connect(
            settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password
        )
        driver.verify_connectivity()
    except Exception as exc:
        pytest.skip(f"Neo4j not reachable: {exc}")
    _skip_if_populated(driver)  # never DETACH DELETE a real build
    with driver.session() as s:
        s.run("MATCH (c:Community) DETACH DELETE c")
        s.run("MATCH (n:Entity) DETACH DELETE n")

    # Chain: Torch Relay -occurred_in-> London ; Pepsi Live -located_in-> London (backward edge)
    entities = [
        _ent("e:relay", "Torch Relay", "EVENT"),
        _ent("e:london", "London"),
        _ent("e:pepsi", "Pepsi Live", "ORGANIZATION"),
        _ent("e:usa", "United States"),
    ]
    relations = [
        ResolvedRelation("e:relay", "occurred_in", "e:london", 2, ("c1", "c2")),
        ResolvedRelation("e:pepsi", "located_in", "e:london", 1, ("c3",)),
    ]
    neo4j_loader.init_constraints(driver)
    neo4j_loader.load_graph(driver, entities, relations)
    yield GraphTools(driver)
    with driver.session() as s:
        s.run("MATCH (n:Entity) DETACH DELETE n")
    driver.close()


def test_link_exact_and_alias(tools) -> None:  # type: ignore[no-untyped-def]
    assert tools.link_entity("london")[0].name == "London"
    assert tools.link_entity("London")[0].match == "exact"
    # "the United States" -> normalized "united states" hits the alias/exact path
    assert tools.link_entity("the United States")[0].name == "United States"
    assert tools.link_entity("no such place xyz") == []


def test_neighbors_carry_predicate_and_provenance(tools) -> None:  # type: ignore[no-untyped-def]
    res = tools.graph_neighbors("London")
    names = {n.name for n in res.neighbors}
    assert {"Torch Relay", "Pepsi Live"} <= names
    relay = next(n for n in res.neighbors if n.name == "Torch Relay")
    assert relay.predicate == "occurred_in"
    assert set(relay.provenance) == {"c1", "c2"}


def test_path_backward_edge_renders_correctly(tools) -> None:  # type: ignore[no-untyped-def]
    res = tools.graph_path("Torch Relay", "Pepsi Live", max_hops=3)
    assert res.hops == 2
    # Torch Relay -occurred_in-> London <-located_in- Pepsi Live, each hop citing provenance
    assert render_path(res) == (
        "2-hop path: Torch Relay -[occurred_in]-> London [c1, c2] <-[located_in]- Pepsi Live [c3]"
    )


def test_path_absent_when_disconnected(tools) -> None:  # type: ignore[no-untyped-def]
    res = tools.graph_path("United States", "London", max_hops=4)
    assert res.hops == -1
    assert "no path" in res.note


def test_community_digest_without_written_summary(tools) -> None:  # type: ignore[no-untyped-def]
    neo4j_loader.run_leiden(tools._driver)  # assign communities
    res = tools.community_summary("London")
    assert res.community_id >= 0
    assert "London" in res.members
    assert res.summary == ""  # summarize step hasn't run


def test_community_summary_served_after_write(tools) -> None:  # type: ignore[no-untyped-def]
    """Regression: summaries are written to :Community via :IN_COMMUNITY (summaries.py) and
    MUST be read back through that traversal. A property-name mismatch here once left 1,484
    paid summaries permanently unserved while the fallback digest masked it."""
    from graphscout.graph.summaries import CommunitySummary, write_summaries

    neo4j_loader.run_leiden(tools._driver)
    res = tools.community_summary("London")
    ent = res.entity
    assert ent is not None
    summary = CommunitySummary(
        community_id=res.community_id,
        summary="A test cluster about London.",
        size=res.size,
        entity_ids=(ent.entity_id,),
    )
    write_summaries(tools._driver, [summary])

    served = tools.community_summary("London")
    assert served.summary == "A test cluster about London."  # the WRITTEN summary, not fallback
    assert "no written summary" not in served.note
