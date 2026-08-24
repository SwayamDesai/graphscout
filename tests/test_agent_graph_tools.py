"""Unit tests for the Phase 5 graph tools: pure row->dataclass mappers (no DB) plus the
entity-linking tier precedence via a tiny fake driver. The live-Neo4j path is covered
separately by the GRAPHSCOUT_NEO4J_IT-guarded integration test."""

from graphscout.agent.graph_tools import (
    CommunityResult,
    GraphTools,
    NeighborsResult,
    PathResult,
    _path_row_to_steps,
    _rows_to_neighbors,
    provenance_chunk_ids,
    render_community,
    render_neighbors,
    render_path,
)


# --- fake driver: maps a query to canned rows by a substring match ------------------------
class _FakeSession:
    def __init__(self, plan: list[tuple[str, list[dict]]]) -> None:
        self._plan = plan

    def run(self, cypher: str, **params: object) -> list[dict]:
        for needle, rows in self._plan:
            if needle in cypher:
                return rows
        return []

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *a: object) -> None:
        return None


class _FakeDriver:
    def __init__(self, plan: list[tuple[str, list[dict]]]) -> None:
        self._plan = plan

    def session(self) -> _FakeSession:
        return _FakeSession(self._plan)


def _match(id_: str, name: str, type_: str = "LOCATION", mc: int = 5) -> dict:
    return {"id": id_, "name": name, "type": type_, "mc": mc}


# --- entity linking tier precedence -------------------------------------------------------
def test_link_prefers_exact_over_alias_and_contains() -> None:
    # All three tiers would match, but exact must win and short-circuit.
    driver = _FakeDriver(
        [
            ("norm_name: $norm", [_match("e:exact", "United States")]),
            ("any(a IN e.aliases", [_match("e:alias", "USA")]),
            ("STARTS WITH", [_match("e:contains", "United States Army")]),
        ]
    )
    matches = GraphTools(driver).link_entity("United States")
    assert [m.entity_id for m in matches] == ["e:exact"]
    assert matches[0].match == "exact"


def test_link_falls_through_to_alias_when_no_exact() -> None:
    driver = _FakeDriver(
        [
            ("norm_name: $norm", []),  # no exact
            ("any(a IN e.aliases", [_match("e:alias", "United States")]),
        ]
    )
    matches = GraphTools(driver).link_entity("the US")
    assert matches[0].entity_id == "e:alias"
    assert matches[0].match == "alias"


def test_link_skips_contains_for_short_mentions() -> None:
    # "us" normalizes to 2 chars -> the contains tier must not fire (would over-match).
    driver = _FakeDriver([("STARTS WITH", [_match("e:contains", "Russia")])])
    assert GraphTools(driver).link_entity("us") == []


def test_link_empty_for_blank_mention() -> None:
    assert GraphTools(_FakeDriver([])).link_entity("   ") == []


# --- path reconstruction (the direction-sensitive logic) ----------------------------------
def test_path_reconstructs_directions_by_id_not_name() -> None:
    # Traversal A -> B -> C. Edge0 points B->A (against traversal); edge1 points B->C (with).
    # Two path nodes deliberately share the display name "X" to prove ids, not names, decide.
    row = {
        "names": ["X", "B", "X"],
        "ids": ["a", "b", "c"],
        "start_ids": ["b", "b"],  # edge0 starts at B (->A), edge1 starts at B (->C)
        "predicates": ["p0", "p1"],
        "chunks": [["c1"], ["c2", "c1"]],
        "hops": 2,
    }
    steps, path_names = _path_row_to_steps(row)
    assert path_names == ("X", "B", "X")
    # edge0: startNode id 'b' != path node id 'a' -> not forward; subject is the start (B).
    assert (steps[0].subject, steps[0].predicate, steps[0].object) == ("B", "p0", "X")
    assert steps[0].forward is False
    # edge1: startNode id 'b' == path node id 'b' -> forward.
    assert (steps[1].subject, steps[1].predicate, steps[1].object) == ("B", "p1", "X")
    assert steps[1].forward is True


def test_render_path_uses_traversal_order_with_real_arrows() -> None:
    row = {
        "names": ["Brazil", "Torch Relay", "London"],
        "ids": ["1", "2", "3"],
        "start_ids": ["2", "2"],  # relay -> Brazil (backward), relay -> London (forward)
        "predicates": ["occurred_in", "occurred_in"],
        "chunks": [["c1"], ["c2"]],
        "hops": 2,
    }
    steps, path_names = _path_row_to_steps(row)
    res = PathResult(src=None, dst=None, steps=steps, path_names=path_names, hops=2)
    rendered = render_path(res)
    # Each hop cites its provenance chunk ids so the model can ground graph-derived claims.
    assert rendered == (
        "2-hop path: Brazil <-[occurred_in]- Torch Relay [c1] -[occurred_in]-> London [c2]"
    )


# --- neighbors + rendering ----------------------------------------------------------------
def test_neighbors_mapping_and_render() -> None:
    rows = [
        {
            "name": "Cairo",
            "type": "LOCATION",
            "predicate": "located_in",
            "direction": "in",
            "count": 3,
            "chunks": ["c1", "c2"],
        }
    ]
    neighbors = _rows_to_neighbors(rows)
    assert neighbors[0].provenance == ("c1", "c2")
    res = NeighborsResult(
        entity=type("E", (), {"name": "Egypt", "type": "LOCATION"})(), neighbors=neighbors
    )
    assert "Egypt (LOCATION)" in render_neighbors(res)
    assert "Cairo" in render_neighbors(res)


def test_render_community_prefers_summary_then_digest() -> None:
    ent = type("E", (), {"name": "NYC", "type": "LOCATION"})()
    with_summary = CommunityResult(
        entity=ent, community_id=1, summary="A big city cluster.", size=5
    )
    assert "A big city cluster." in render_community(with_summary)
    digest = CommunityResult(
        entity=ent, community_id=1, summary="", members=("NYC", "Brooklyn"), size=5
    )
    assert "members: NYC, Brooklyn" in render_community(digest)


def test_provenance_union_dedups_and_sorts() -> None:
    n = NeighborsResult(
        entity=None,
        neighbors=_rows_to_neighbors(
            [
                {
                    "name": "x",
                    "type": "T",
                    "predicate": "p",
                    "direction": "out",
                    "count": 1,
                    "chunks": ["c2", "c1"],
                }
            ]
        ),
    )
    steps, path_names = _path_row_to_steps(
        {
            "names": ["a", "b"],
            "ids": ["1", "2"],
            "start_ids": ["1"],
            "predicates": ["p"],
            "chunks": [["c1", "c3"]],
            "hops": 1,
        }
    )
    p = PathResult(src=None, dst=None, steps=steps, path_names=path_names, hops=1)
    assert provenance_chunk_ids(n, p) == ("c1", "c2", "c3")
