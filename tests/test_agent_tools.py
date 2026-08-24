"""Agent tool schemas + dispatch (no LLM, no DB — fakes for the graph and retriever)."""

import pytest

from graphscout.agent.graph_tools import NeighborsResult, PathResult, PathStep
from graphscout.agent.tools import FINISH, Toolbox, accumulate_provenance, tool_schemas
from graphscout.retrieval.base import ScoredChunk


def test_schemas_cover_every_tool_and_are_wellformed() -> None:
    schemas = tool_schemas()
    names = {s["name"] for s in schemas}
    assert names == {
        "vector_search",
        "graph_neighbors",
        "graph_path",
        "community_summary",
        FINISH,
    }
    for s in schemas:
        assert s["input_schema"]["type"] == "object"
        assert s.get("description")
        assert set(s["input_schema"].get("required", [])) <= set(s["input_schema"]["properties"])


class _FakeGraph:
    def graph_neighbors(self, entity: str, *, k: int = 15) -> NeighborsResult:
        from graphscout.agent.graph_tools import EntityMatch, Neighbor

        ent = EntityMatch("e:1", entity, "LOCATION", 3, "exact")
        nb = Neighbor("Cairo", "LOCATION", "located_in", "in", 2, ("c1", "c2"))
        return NeighborsResult(entity=ent, neighbors=(nb,))

    def graph_path(self, src: str, dst: str, *, max_hops: int = 4) -> PathResult:
        step = PathStep(src, "located_in", dst, ("c3",), forward=True)
        return PathResult(src=None, dst=None, steps=(step,), path_names=(src, dst), hops=1)

    def community_summary(self, entity: str):  # type: ignore[no-untyped-def]
        from graphscout.agent.graph_tools import CommunityResult, EntityMatch

        ent = EntityMatch("e:1", entity, "LOCATION", 3, "exact")
        return CommunityResult(
            entity=ent, community_id=1, summary="", members=(entity, "Other"), size=2
        )


class _FakeRetriever:
    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        return [ScoredChunk("c9", "p9", "Title", "body text", 0.9, "dense")][:k]


def _box() -> Toolbox:
    return Toolbox(_FakeGraph(), _FakeRetriever())  # type: ignore[arg-type]


def test_vector_search_returns_chunk_provenance() -> None:
    out = _box().run("vector_search", {"query": "egypt", "k": 3})
    assert "c9" in out.text
    assert out.provenance == ("c9",)


def test_graph_neighbors_carries_edge_provenance() -> None:
    out = _box().run("graph_neighbors", {"entity": "Egypt"})
    assert "Cairo" in out.text
    assert set(out.provenance) == {"c1", "c2"}


def test_graph_path_provenance_and_render() -> None:
    out = _box().run("graph_path", {"src": "A", "dst": "B"})
    assert "1-hop path" in out.text
    assert out.provenance == ("c3",)


def test_community_summary_has_no_provenance() -> None:
    # a community digest is orientation, not a citable fact -> no provenance fed to grounding
    out = _box().run("community_summary", {"entity": "Egypt"})
    assert "members:" in out.text
    assert out.provenance == ()


def test_missing_optional_k_uses_default() -> None:
    # k omitted (and explicit None) must fall back, not crash
    assert _box().run("vector_search", {"query": "x", "k": None}).text
    assert _box().run("vector_search", {"query": "x"}).text


def test_finish_is_terminal_and_unknown_rejected() -> None:
    with pytest.raises(ValueError, match="terminal"):
        _box().run(FINISH, {"answer": "done"})
    with pytest.raises(ValueError, match="unknown tool"):
        _box().run("nope", {})


def test_accumulate_provenance_unions_and_sorts() -> None:
    box = _box()
    outs = [
        box.run("vector_search", {"query": "x"}),
        box.run("graph_neighbors", {"entity": "Egypt"}),
        box.run("graph_path", {"src": "A", "dst": "B"}),
    ]
    assert accumulate_provenance(outs) == ("c1", "c2", "c3", "c9")
