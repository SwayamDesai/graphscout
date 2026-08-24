"""The agent's tool surface: the schemas the model sees, and the dispatch that runs a tool
call and returns rendered text + provenance.

Five tools (ADR-009): `vector_search` (semantic recall over the corpus), the three graph
tools (`graph_neighbors`, `graph_path`, `community_summary`) from graph_tools, and `finish`
(emit the grounded answer). The orchestration loop is separate — this module is just the
tool contract and execution, so it is pure of any LLM call and unit-testable with fakes.

Every non-finish call returns a `ToolOutcome`: the text that goes back to the model as the
tool_result, plus the provenance chunk ids it touched. The loop accumulates provenance across
calls so the final grounding check can confirm the answer traces to real corpus evidence.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from graphscout.agent.graph_tools import (
    GraphTools,
    provenance_chunk_ids,
    render_community,
    render_neighbors,
    render_path,
)
from graphscout.retrieval.base import ScoredChunk

FINISH = "finish"


class _Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[ScoredChunk]: ...


@dataclass(frozen=True)
class ToolOutcome:
    text: str
    provenance: tuple[str, ...] = ()


def tool_schemas() -> list[dict[str, Any]]:
    """Anthropic tool-use definitions. Descriptions double as routing guidance — they tell the
    model *when* each tool beats the others, which is the whole point of the agentic arm."""
    return [
        {
            "name": "vector_search",
            "description": (
                "Semantic search over the corpus text. Best for finding passages about a topic, "
                "or when you don't yet have a precise entity name to look up in the graph. "
                "Returns the top matching chunks with their titles."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "natural-language search query"},
                    "k": {"type": "integer", "description": "how many chunks (default 5)"},
                },
                "required": ["query"],
            },
        },
        {
            "name": "graph_neighbors",
            "description": (
                "Look up what the knowledge graph knows directly about ONE entity: its typed "
                "relations to other entities (e.g. born_in, member_of, located_in), with the "
                "corpus chunks that stated each. Use when you have a specific named entity and "
                "want its immediate facts."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "description": "entity name/mention to look up"},
                    "k": {"type": "integer", "description": "max neighbors (default 15)"},
                },
                "required": ["entity"],
            },
        },
        {
            "name": "graph_path",
            "description": (
                "Find the shortest chain of relations connecting TWO entities. This is the "
                "multi-hop bridge a plain search can't give you — use it when a question links "
                "two things and you need the connecting facts between them."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "src": {"type": "string", "description": "first entity"},
                    "dst": {"type": "string", "description": "second entity"},
                    "max_hops": {"type": "integer", "description": "hop cap (default 4)"},
                },
                "required": ["src", "dst"],
            },
        },
        {
            "name": "community_summary",
            "description": (
                "Get the topical cluster (Leiden community) an entity belongs to — a high-level "
                "digest of the entities and relations around it. Use for broad 'what is the "
                "context around X' questions rather than a single precise fact."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string", "description": "entity whose community to fetch"}
                },
                "required": ["entity"],
            },
        },
        {
            "name": FINISH,
            "description": (
                "Emit the final answer. Call this ONLY once the gathered evidence supports it. "
                "If the evidence is insufficient to answer, say so in `answer` rather than "
                "guessing."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string", "description": "the final answer text"},
                    "supporting_chunk_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "chunk ids from tool results that support the answer",
                    },
                },
                "required": ["answer"],
            },
        },
    ]


def _get(tool_input: dict[str, Any], key: str, default: Any) -> Any:
    val = tool_input.get(key, default)
    return val if val is not None else default


class Toolbox:
    """Runs a tool call against the live retriever + graph. The `finish` tool is handled by the
    loop (it ends the turn), not here — `run` raises if asked to execute it."""

    def __init__(self, graph_tools: GraphTools, retriever: _Retriever) -> None:
        self._graph = graph_tools
        self._retriever = retriever

    def run(self, name: str, tool_input: dict[str, Any]) -> ToolOutcome:
        if name == "vector_search":
            return self._vector_search(tool_input)
        if name == "graph_neighbors":
            nb = self._graph.graph_neighbors(
                str(tool_input["entity"]), k=int(_get(tool_input, "k", 15))
            )
            return ToolOutcome(render_neighbors(nb), provenance_chunk_ids(nb))
        if name == "graph_path":
            path = self._graph.graph_path(
                str(tool_input["src"]),
                str(tool_input["dst"]),
                max_hops=int(_get(tool_input, "max_hops", 4)),
            )
            return ToolOutcome(render_path(path), provenance_chunk_ids(path))
        if name == "community_summary":
            comm = self._graph.community_summary(str(tool_input["entity"]))
            # community provenance is coarse (the whole cluster), so we don't feed it to the
            # grounding check — a community digest is orientation, not a citable fact.
            return ToolOutcome(render_community(comm))
        if name == FINISH:
            raise ValueError("finish is terminal — the loop handles it, not Toolbox.run")
        raise ValueError(f"unknown tool: {name!r}")

    _MAX_SEARCH_K = 10  # caps evidence-gathering per call: keeps the gathered-provenance set
    # (and the evidence metrics scored over it) bounded, so an agent can't inflate coverage by
    # spamming one giant search.

    def _vector_search(self, tool_input: dict[str, Any]) -> ToolOutcome:
        query = str(tool_input["query"])
        k = min(int(_get(tool_input, "k", 5)), self._MAX_SEARCH_K)
        chunks = self._retriever.retrieve(query, k)
        if not chunks:
            return ToolOutcome("no results")
        lines = [f"- [{c.chunk_id}] {c.title}: {c.text[:240]}" for c in chunks]
        return ToolOutcome("\n".join(lines), tuple(c.chunk_id for c in chunks))


def accumulate_provenance(outcomes: Sequence[ToolOutcome]) -> tuple[str, ...]:
    """Sorted union of every chunk id the tool calls cited — the grounding check confirms the
    final answer's supporting_chunk_ids are a subset of this."""
    ids: set[str] = set()
    for o in outcomes:
        ids.update(o.provenance)
    return tuple(sorted(ids))
