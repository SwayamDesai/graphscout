"""Phase 5 graph retrieval tools: the agent's typed view of the Neo4j knowledge graph.

Three read tools, plus the query-time entity linking they all depend on:

- **link_entity(mention)** — the agent speaks in free-text mentions ("the US", "Obama");
  every graph tool must first resolve that to a canonical node. Linking mirrors the offline
  resolver's precedence (normalized-exact → alias → contains), but at *query* time and
  index-backed (the `norm_name` index the loader writes), so it stays O(matches) not O(V).
- **graph_neighbors(mention, k)** — the entity's typed 1-hop edges. This is the graph arm's
  answer to "what do we know directly about X", with the predicate and provenance chunk ids
  so the agent can ground a claim in the corpus text that stated it.
- **graph_path(src, dst, max_hops)** — the shortest typed path between two entities. This is
  the multi-hop bridge a naive vector search can't produce: it surfaces the *chain* of facts
  connecting two things the question mentions.
- **community_summary(mention)** — the Leiden community the entity belongs to. Returns the
  written summary if the (paid) summarize step has run; otherwise degrades gracefully to a
  structured digest of the community's members and internal edges, so the tool is useful even
  before summaries exist.

Design (matches neo4j_loader): pure result dataclasses + Cypher constants are import-clean and
unit-testable; only the thin `GraphTools` methods need a live driver. Every tool returns a
small, JSON-serializable dataclass — that becomes the tool-result payload the agent reads, and
the `provenance` chunk ids are what the grounding check verifies a final answer against.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from graphscout.graph.resolution import normalize_name

# --- Tool result types --------------------------------------------------------------------


@dataclass(frozen=True)
class EntityMatch:
    entity_id: str
    name: str
    type: str
    mention_count: int
    match: str  # how it linked: "exact" | "alias" | "contains"


@dataclass(frozen=True)
class Neighbor:
    name: str
    type: str
    predicate: str
    direction: str  # "out" (entity->neighbor) or "in" (neighbor->entity)
    count: int
    provenance: tuple[str, ...]  # chunk ids that stated this edge


@dataclass(frozen=True)
class NeighborsResult:
    entity: EntityMatch | None
    neighbors: tuple[Neighbor, ...] = ()
    note: str = ""  # e.g. "no such entity" / "entity has no edges"


@dataclass(frozen=True)
class PathStep:
    subject: str  # true semantic subject (edge start) — the triple is correct for grounding
    predicate: str
    object: str  # true semantic object (edge end)
    provenance: tuple[str, ...]
    forward: bool = True  # does the edge point along the path's traversal direction?


@dataclass(frozen=True)
class PathResult:
    src: EntityMatch | None
    dst: EntityMatch | None
    steps: tuple[PathStep, ...] = ()
    path_names: tuple[str, ...] = ()  # nodes in traversal order (for correct chain rendering)
    hops: int = -1  # -1 = no path (or an endpoint didn't link)
    note: str = ""


@dataclass(frozen=True)
class CommunityResult:
    entity: EntityMatch | None
    community_id: int = -1
    summary: str = ""  # written summary, if the summarize step has run
    members: tuple[str, ...] = ()  # fallback digest: top member names
    size: int = 0
    note: str = ""


# --- Cypher (module-level constants; the driver layer just runs them) ----------------------

# Entity linking, cheapest/highest-precision first. Each returns candidate nodes ranked by
# mention_count so the most-attested sense wins ties.
_LINK_EXACT = (
    "MATCH (e:Entity {norm_name: $norm}) "
    "RETURN e.entity_id AS id, e.name AS name, e.type AS type, e.mention_count AS mc "
    "ORDER BY e.mention_count DESC LIMIT $limit"
)
_LINK_ALIAS = (
    "MATCH (e:Entity) WHERE any(a IN e.aliases WHERE toLower(a) = $raw OR toLower(a) = $norm) "
    "RETURN e.entity_id AS id, e.name AS name, e.type AS type, e.mention_count AS mc "
    "ORDER BY e.mention_count DESC LIMIT $limit"
)
# Word-boundary containment only: the mention must appear as a whole token in the name, never
# as a mid-word substring (which made "us" match "r-us-sia"). Exact-equality is already covered
# by the tier above, so this handles partial mentions like "York" -> "New York City".
_LINK_CONTAINS = (
    "MATCH (e:Entity) WHERE e.norm_name STARTS WITH $norm_sp OR e.norm_name ENDS WITH $sp_norm "
    "OR e.norm_name CONTAINS $sp_norm_sp "
    "RETURN e.entity_id AS id, e.name AS name, e.type AS type, e.mention_count AS mc "
    "ORDER BY e.mention_count DESC LIMIT $limit"
)
_MIN_CONTAINS_LEN = 3  # don't fuzzy-match on 1-2 char tokens; too indiscriminate

_NEIGHBORS = (
    "MATCH (e:Entity {entity_id: $id})-[r:RELATED]-(n:Entity) "
    "RETURN n.name AS name, n.type AS type, r.predicate AS predicate, "
    "  CASE WHEN startNode(r) = e THEN 'out' ELSE 'in' END AS direction, "
    "  r.count AS count, r.chunk_ids AS chunks "
    "ORDER BY r.count DESC, n.mention_count DESC LIMIT $k"
)

# Shortest path over undirected RELATED edges, bounded hops. We return node *ids* alongside
# names so step direction is reconstructed by id (robust when two distinct nodes share a name),
# and each hop's predicate + provenance for grounding.
_PATH = (
    "MATCH (s:Entity {entity_id: $src}), (t:Entity {entity_id: $dst}) "
    "MATCH p = shortestPath((s)-[:RELATED*..%d]-(t)) "
    "RETURN [n IN nodes(p) | n.name] AS names, "
    "  [n IN nodes(p) | n.entity_id] AS ids, "
    "  [r IN relationships(p) | r.predicate] AS predicates, "
    "  [r IN relationships(p) | startNode(r).entity_id] AS start_ids, "
    "  [r IN relationships(p) | r.chunk_ids] AS chunks, length(p) AS hops"
)

_COMMUNITY_OF = "MATCH (e:Entity {entity_id: $id}) RETURN e.community AS community"
# The summarize step writes summaries onto :Community nodes linked via :IN_COMMUNITY
# (summaries.WRITE_COMMUNITIES) — read them back through that traversal, not off the entity.
_COMMUNITY_SUMMARY = (
    "MATCH (e:Entity {entity_id: $id})-[:IN_COMMUNITY]->(c:Community) "
    "RETURN c.summary AS summary LIMIT 1"
)
_COMMUNITY_MEMBERS = (
    "MATCH (e:Entity {community: $c}) "
    "RETURN e.name AS name ORDER BY e.mention_count DESC LIMIT $limit"
)
_COMMUNITY_SIZE = "MATCH (e:Entity {community: $c}) RETURN count(e) AS size"

_MAX_HOPS_CAP = 6  # keep shortestPath bounded; deeper "paths" aren't meaningful evidence


# --- Pure row -> dataclass mappers (no driver; unit-tested directly) ------------------------


def _rows_to_matches(rows: list[dict[str, Any]], kind: str) -> list[EntityMatch]:
    return [EntityMatch(r["id"], r["name"], r["type"], int(r["mc"]), kind) for r in rows]


def _rows_to_neighbors(rows: list[dict[str, Any]]) -> tuple[Neighbor, ...]:
    return tuple(
        Neighbor(
            name=r["name"],
            type=r["type"],
            predicate=r["predicate"],
            direction=r["direction"],
            count=int(r["count"]),
            provenance=tuple(r["chunks"] or ()),
        )
        for r in rows
    )


def _path_row_to_steps(row: dict[str, Any]) -> tuple[tuple[PathStep, ...], tuple[str, ...]]:
    """Reconstruct directed steps + traversal-order names from one shortestPath row. Pure so the
    direction logic (the subtle part: an edge can point against traversal order, and duplicate
    display names must not flip it) is unit-testable without a database."""
    names, ids, starts = row["names"], row["ids"], row["start_ids"]
    steps: list[PathStep] = []
    for i in range(len(row["predicates"])):
        forward = starts[i] == ids[i]
        subj, obj = (names[i], names[i + 1]) if forward else (names[i + 1], names[i])
        steps.append(
            PathStep(
                subject=subj,
                predicate=row["predicates"][i],
                object=obj,
                provenance=tuple(row["chunks"][i] or ()),
                forward=forward,
            )
        )
    return tuple(steps), tuple(names)


class GraphTools:
    """Thin, stateful wrapper over a Neo4j driver exposing the agent's graph tools."""

    def __init__(self, driver: Any, *, link_limit: int = 5) -> None:
        self._driver = driver
        self._link_limit = link_limit

    def _rows(self, cypher: str, **params: Any) -> list[dict[str, Any]]:
        with self._driver.session() as session:
            return [dict(r) for r in session.run(cypher, **params)]

    # --- entity linking -------------------------------------------------------------------
    def link_entity(self, mention: str) -> list[EntityMatch]:
        """Resolve a free-text mention to ranked candidate nodes. Empty list = no match."""
        norm = normalize_name(mention)
        if not norm:
            return []
        tiers: list[tuple[str, str, dict[str, Any]]] = [
            (_LINK_EXACT, "exact", {"norm": norm}),
            (_LINK_ALIAS, "alias", {"raw": mention.strip().lower(), "norm": norm}),
        ]
        # The contains fallback only fires for discriminative mentions (>= 3 chars), and only
        # on whole-token boundaries — see _LINK_CONTAINS.
        if len(norm) >= _MIN_CONTAINS_LEN:
            tiers.append(
                (
                    _LINK_CONTAINS,
                    "contains",
                    {"norm_sp": f"{norm} ", "sp_norm": f" {norm}", "sp_norm_sp": f" {norm} "},
                )
            )
        for cypher, kind, param in tiers:
            rows = self._rows(cypher, limit=self._link_limit, **param)
            if rows:
                return _rows_to_matches(rows, kind)
        return []

    def _best(self, mention: str) -> EntityMatch | None:
        matches = self.link_entity(mention)
        return matches[0] if matches else None

    # --- tools ----------------------------------------------------------------------------
    def graph_neighbors(self, mention: str, *, k: int = 15) -> NeighborsResult:
        ent = self._best(mention)
        if ent is None:
            return NeighborsResult(entity=None, note=f"no entity linked for {mention!r}")
        rows = self._rows(_NEIGHBORS, id=ent.entity_id, k=k)
        neighbors = _rows_to_neighbors(rows)
        note = "" if neighbors else "entity has no graph edges (try vector_search)"
        return NeighborsResult(entity=ent, neighbors=neighbors, note=note)

    def graph_path(self, src: str, dst: str, *, max_hops: int = 4) -> PathResult:
        s_ent, t_ent = self._best(src), self._best(dst)
        if s_ent is None or t_ent is None:
            missing = src if s_ent is None else dst
            return PathResult(src=s_ent, dst=t_ent, note=f"no entity linked for {missing!r}")
        if s_ent.entity_id == t_ent.entity_id:
            return PathResult(src=s_ent, dst=t_ent, hops=0, note="src and dst link to same node")
        hops = max(1, min(int(max_hops), _MAX_HOPS_CAP))
        rows = self._rows(_PATH % hops, src=s_ent.entity_id, dst=t_ent.entity_id)
        if not rows:
            return PathResult(src=s_ent, dst=t_ent, note=f"no path within {hops} hops")
        steps, path_names = _path_row_to_steps(rows[0])
        return PathResult(
            src=s_ent, dst=t_ent, steps=steps, path_names=path_names, hops=int(rows[0]["hops"])
        )

    def community_summary(self, mention: str, *, members: int = 20) -> CommunityResult:
        ent = self._best(mention)
        if ent is None:
            return CommunityResult(entity=None, note=f"no entity linked for {mention!r}")
        crows = self._rows(_COMMUNITY_OF, id=ent.entity_id)
        if not crows or crows[0]["community"] is None:
            return CommunityResult(entity=ent, note="entity has no community assignment")
        cid = int(crows[0]["community"])
        srows = self._rows(_COMMUNITY_SUMMARY, id=ent.entity_id)
        summary = (srows[0]["summary"] or "") if srows else ""
        size = int(self._rows(_COMMUNITY_SIZE, c=cid)[0]["size"])
        member_rows = self._rows(_COMMUNITY_MEMBERS, c=cid, limit=members)
        member_names = tuple(r["name"] for r in member_rows)
        note = "" if summary else "no written summary yet — showing member digest"
        return CommunityResult(
            entity=ent,
            community_id=cid,
            summary=summary,
            members=member_names,
            size=size,
            note=note,
        )


# --- Agent-facing rendering ----------------------------------------------------------------
# The agent reads tool results as text in its scratchpad; these keep that rendering in one
# place (and out of the prompt), so the tool contract and its serialization evolve together.


def _cite(provenance: tuple[str, ...], *, cap: int = 3) -> str:
    """Render an edge's provenance chunk ids so the model can cite graph evidence. Without
    this, graph-derived facts were structurally uncitable — the grounding check requires ids
    the model has *seen*, and only vector_search used to show any."""
    if not provenance:
        return ""
    shown = ", ".join(provenance[:cap])
    return f" [{shown}]"


def render_neighbors(res: NeighborsResult, *, limit: int = 15) -> str:
    if res.entity is None:
        return res.note
    header = f"{res.entity.name} ({res.entity.type})"
    if not res.neighbors:
        return f"{header}: {res.note}"
    lines = [
        f"- {n.name} [{n.predicate} {'→' if n.direction == 'out' else '←'}] "
        f"({n.type}){_cite(n.provenance)}"
        for n in res.neighbors[:limit]
    ]
    return header + " — neighbors:\n" + "\n".join(lines)


def render_path(res: PathResult) -> str:
    if not res.steps or not res.path_names:
        return res.note or "no path"
    # Render along traversal order, with each arrow pointing in the edge's real semantic
    # direction — so the chain reads correctly even when an edge runs against the path.
    parts = [res.path_names[0]]
    for i, s in enumerate(res.steps):
        arrow = f"-[{s.predicate}]->" if s.forward else f"<-[{s.predicate}]-"
        parts.append(f"{arrow} {res.path_names[i + 1]}{_cite(s.provenance)}")
    return f"{res.hops}-hop path: " + " ".join(parts)


def render_community(res: CommunityResult, *, limit: int = 20) -> str:
    if res.entity is None:
        return res.note
    if res.summary:
        return f"Community {res.community_id} (size {res.size}): {res.summary}"
    digest = ", ".join(res.members[:limit])
    return f"Community {res.community_id} (size {res.size}), members: {digest}"


def provenance_chunk_ids(*results: NeighborsResult | PathResult) -> tuple[str, ...]:
    """Union of every provenance chunk id a set of tool results cited — the grounding check
    uses this to confirm a final answer traces back to real corpus text."""
    ids: set[str] = set()
    for res in results:
        if isinstance(res, NeighborsResult):
            for n in res.neighbors:
                ids.update(n.provenance)
        elif isinstance(res, PathResult):
            for s in res.steps:
                ids.update(s.provenance)
    return tuple(sorted(ids))
