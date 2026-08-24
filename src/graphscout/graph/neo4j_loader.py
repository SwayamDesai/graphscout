"""Load resolved entities/relations into Neo4j and detect communities with GDS Leiden.

Idempotent by construction (pre-mortem mitigation #2): a clean CLI rebuild first deletes the
old `:Entity`/`:Community` graph, then nodes and edges are `MERGE`d on content-derived keys.
Every node and edge carries chunk-id provenance so a retrieved graph fact can be traced back
to the corpus text that stated it.

Community detection runs **inside** Neo4j via the Graph Data Science plugin (Leiden), not a
client-side library: project an undirected, edge-count-weighted graph, run Leiden, write the
`community` id back onto each node. Leiden (over Louvain) for its guarantee against badly-
connected communities — it matters when the downstream graph-RAG arm summarizes each
community as a retrieval unit (ADR-008).

Cypher parameter building is separated from execution (`entity_params` / `relation_params`
are pure and unit-tested); only the thin `*_run`/driver functions need a live database.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from graphscout.graph.resolution import ResolvedEntity, ResolvedRelation, normalize_name

GRAPH_NAME = "kg"  # GDS in-memory projection name

# One node label (:Entity) with a `type` property, and one relationship type (:RELATED)
# with a `predicate` property. A single relationship type keeps the GDS projection and
# Cypher parameter-free (no APOC / dynamic types) while `predicate` preserves the closed
# schema for the agent's typed graph tools in Phase 5.
CONSTRAINTS = (
    "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.entity_id IS UNIQUE",
    "CREATE INDEX entity_type IF NOT EXISTS FOR (e:Entity) ON (e.type)",
    "CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name)",
    # `norm_name` is the query-time entity-linking key (Phase 5 tools): the agent hands us a
    # free-text mention, we normalize it the same way and hit this index instead of scanning.
    "CREATE INDEX entity_norm_name IF NOT EXISTS FOR (e:Entity) ON (e.norm_name)",
)

MERGE_ENTITIES = """
UNWIND $rows AS row
MERGE (e:Entity {entity_id: row.entity_id})
SET e.name = row.name,
    e.norm_name = row.norm_name,
    e.type = row.type,
    e.aliases = row.aliases,
    e.mention_count = row.mention_count,
    e.chunk_ids = row.chunk_ids
"""

MERGE_RELATIONS = """
UNWIND $rows AS row
MATCH (s:Entity {entity_id: row.subject_id})
MATCH (o:Entity {entity_id: row.object_id})
MERGE (s)-[r:RELATED {predicate: row.predicate}]->(o)
SET r.count = row.count,
    r.chunk_ids = row.chunk_ids
"""


@dataclass(frozen=True)
class LeidenStats:
    community_count: int
    node_count: int
    modularity: float


@dataclass(frozen=True)
class Community:
    """One detected community: its member entities and the edges among them (both used to
    write the community summary)."""

    community_id: int
    entities: tuple[ResolvedEntity, ...]
    relations: tuple[ResolvedRelation, ...]


def entity_params(entities: Sequence[ResolvedEntity]) -> list[dict[str, Any]]:
    return [
        {
            "entity_id": e.entity_id,
            "name": e.name,
            "norm_name": normalize_name(e.name),
            "type": e.type,
            "aliases": list(e.aliases),
            "mention_count": e.mention_count,
            "chunk_ids": list(e.chunk_ids),
        }
        for e in entities
    ]


def relation_params(relations: Sequence[ResolvedRelation]) -> list[dict[str, Any]]:
    return [
        {
            "subject_id": r.subject_id,
            "predicate": r.predicate,
            "object_id": r.object_id,
            "count": r.count,
            "chunk_ids": list(r.chunk_ids),
        }
        for r in relations
    ]


def connect(uri: str, user: str, password: str) -> Any:
    """Return a Neo4j driver. Imported lazily so importing this module (and the whole graph
    package, e.g. in unit tests) doesn't require the driver or a running database."""
    from neo4j import GraphDatabase

    return GraphDatabase.driver(uri, auth=(user, password))


def init_constraints(driver: Any) -> None:
    with driver.session() as session:
        for stmt in CONSTRAINTS:
            session.run(stmt)


def clear_graph(driver: Any) -> None:
    """Delete the previous GraphScout graph before a rebuild.

    This keeps benchmark artifacts honest when the new extraction scope is smaller or selected
    differently. Constraints and indexes are preserved; only data nodes/relationships are removed.
    """
    with driver.session() as session:
        session.run("MATCH (n) WHERE n:Entity OR n:Community DETACH DELETE n").consume()


def load_graph(
    driver: Any,
    entities: Sequence[ResolvedEntity],
    relations: Sequence[ResolvedRelation],
    *,
    batch_size: int = 1000,
) -> None:
    """MERGE all entities then all relations, in batches."""
    e_rows = entity_params(entities)
    r_rows = relation_params(relations)
    with driver.session() as session:
        for start in range(0, len(e_rows), batch_size):
            session.run(MERGE_ENTITIES, rows=e_rows[start : start + batch_size])
        for start in range(0, len(r_rows), batch_size):
            session.run(MERGE_RELATIONS, rows=r_rows[start : start + batch_size])


def run_leiden(driver: Any, *, write_property: str = "community") -> LeidenStats:
    """Project an undirected, count-weighted graph and run GDS Leiden, writing community ids
    back onto nodes. Drops any stale projection first so the call is idempotent.

    `randomSeed: 42` + `concurrency: 1` make Leiden deterministic: on the same graph it
    assigns the same community ids every run. That's what lets a re-run produce byte-identical
    community summaries (unchanged `format_community` input -> cache hits), instead of
    reshuffling membership and forcing a re-spend on the summary step (ADR-008 reproducibility;
    concurrency: 1 is required for the seed to be honored, at some speed cost)."""
    if not write_property.isidentifier():
        raise ValueError(f"write_property must be a plain identifier, got {write_property!r}")
    with driver.session() as session:
        session.run(
            "CALL gds.graph.exists($g) YIELD exists "
            "WITH exists WHERE exists "
            "CALL gds.graph.drop($g) YIELD graphName RETURN graphName",
            g=GRAPH_NAME,
        ).consume()
        session.run(
            """
            CALL gds.graph.project(
              $g,
              'Entity',
              {RELATED: {orientation: 'UNDIRECTED', properties: 'count'}}
            )
            """,
            g=GRAPH_NAME,
        ).consume()
        rec = session.run(
            """
            CALL gds.leiden.write($g, {
              writeProperty: $prop,
              relationshipWeightProperty: 'count',
              randomSeed: 42,
              concurrency: 1
            })
            YIELD communityCount, nodePropertiesWritten, modularity
            RETURN communityCount AS cc, nodePropertiesWritten AS npw, modularity AS mod
            """,
            g=GRAPH_NAME,
            prop=write_property,
        ).single()
        session.run("CALL gds.graph.drop($g) YIELD graphName RETURN graphName", g=GRAPH_NAME)
    assert rec is not None
    return LeidenStats(
        community_count=int(rec["cc"]),
        node_count=int(rec["npw"]),
        modularity=float(rec["mod"]),
    )


def read_communities(driver: Any, *, community_property: str = "community") -> list[Community]:
    """Read entities grouped by community, plus each community's internal edges (both
    endpoints in the same community). This is the input to community summarization."""
    if not community_property.isidentifier():
        raise ValueError(
            f"community_property must be a plain identifier, got {community_property!r}"
        )
    ents_by_comm: dict[int, list[ResolvedEntity]] = {}
    rels_by_comm: dict[int, list[ResolvedRelation]] = {}
    with driver.session() as session:
        for rec in session.run(
            f"MATCH (e:Entity) RETURN e.entity_id AS id, e.name AS name, e.type AS type, "
            f"e.aliases AS aliases, e.mention_count AS mc, e.chunk_ids AS chunks, "
            f"e.`{community_property}` AS comm"
        ):
            if rec["comm"] is None:
                continue
            comm = int(rec["comm"])
            ents_by_comm.setdefault(comm, []).append(
                ResolvedEntity(
                    entity_id=rec["id"],
                    name=rec["name"],
                    type=rec["type"],
                    aliases=tuple(rec["aliases"] or ()),
                    mention_count=int(rec["mc"]),
                    chunk_ids=tuple(rec["chunks"] or ()),
                )
            )
        for rec in session.run(
            f"MATCH (s:Entity)-[r:RELATED]->(o:Entity) "
            f"WHERE s.`{community_property}` = o.`{community_property}` "
            f"AND s.`{community_property}` IS NOT NULL "
            f"RETURN s.entity_id AS s, r.predicate AS p, o.entity_id AS o, "
            f"r.count AS count, r.chunk_ids AS chunks, s.`{community_property}` AS comm"
        ):
            comm = int(rec["comm"])
            rels_by_comm.setdefault(comm, []).append(
                ResolvedRelation(
                    subject_id=rec["s"],
                    predicate=rec["p"],
                    object_id=rec["o"],
                    count=int(rec["count"]),
                    chunk_ids=tuple(rec["chunks"] or ()),
                )
            )
    return [
        Community(
            community_id=comm,
            entities=tuple(ents),
            relations=tuple(rels_by_comm.get(comm, ())),
        )
        for comm, ents in sorted(ents_by_comm.items())
    ]
