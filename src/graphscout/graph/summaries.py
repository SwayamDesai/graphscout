"""Community summaries: one short, searchable blurb per Leiden community.

Graph-RAG retrieves at two granularities — individual entity neighborhoods and whole-
community summaries. The community summary is what lets the agent answer "big picture"
questions that no single chunk states, by matching a question against a cluster's summary
instead of a paragraph.

Second paid step of Phase 4 (Haiku, batched, cached system prefix). Formatting + request
building are pure and testable; only `run_summaries` spends. Very large communities are
capped by salience (top entities by mention count, top edges by support count) so one giant
community can't blow the request context or dominate cost — the cap is recorded in the
prompt so the model knows it's seeing the most-central slice.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from graphscout.graph.neo4j_loader import Community
from graphscout.llm.client import LLMClient, LLMRequest
from graphscout.prompt_loader import load_prompt

SUMMARY_PROMPT = "community_summary.md"
MAX_ENTITIES = 40  # per community, by mention count
MAX_RELATIONS = 60  # per community, by support count
MIN_COMMUNITY_SIZE = 2  # a lone node isn't a community worth summarizing

WRITE_COMMUNITIES = """
UNWIND $rows AS row
MERGE (c:Community {community_id: row.community_id})
SET c.summary = row.summary, c.size = row.size
WITH c, row
MATCH (e:Entity {entity_id: row.entity_id})
MERGE (e)-[:IN_COMMUNITY]->(c)
"""


@dataclass(frozen=True)
class CommunitySummary:
    community_id: int
    summary: str
    size: int
    entity_ids: tuple[str, ...]


def load_system_prompt() -> tuple[str, str]:
    return load_prompt(SUMMARY_PROMPT)


def format_community(community: Community) -> str:
    """Entity + relation listing for one community, capped by salience."""
    entities = sorted(community.entities, key=lambda e: (-e.mention_count, e.name))
    name_by_id = {e.entity_id: e.name for e in community.entities}
    kept = entities[:MAX_ENTITIES]
    lines = [f"Entities ({len(entities)} total, showing {len(kept)}):"]
    lines += [f"- {e.name} [{e.type}]" for e in kept]

    relations = sorted(community.relations, key=lambda r: (-r.count, r.predicate))[:MAX_RELATIONS]
    # Only render edges whose endpoints are both in the kept-entity set, so the model isn't
    # shown a relation referencing an entity it can't see.
    kept_ids = {e.entity_id for e in kept}
    rel_lines = [
        f"- {name_by_id[r.subject_id]} {r.predicate} {name_by_id[r.object_id]}"
        for r in relations
        if r.subject_id in kept_ids and r.object_id in kept_ids
    ]
    if rel_lines:
        lines += ["", f"Relations (showing {len(rel_lines)}):", *rel_lines]
    return "\n".join(lines)


def summarizable(communities: Sequence[Community]) -> list[Community]:
    """Communities large enough to summarize: at least MIN_COMMUNITY_SIZE (2) entities, so
    lone singleton nodes are skipped."""
    return [c for c in communities if len(c.entities) >= MIN_COMMUNITY_SIZE]


def build_summary_request(
    community: Community, *, model: str, system: str, max_tokens: int = 400
) -> LLMRequest:
    return LLMRequest(
        # Batches-API custom_id must match ^[a-zA-Z0-9_-]{1,64}$ — no colon.
        custom_id=f"community_{community.community_id}",
        system=system,
        messages=[{"role": "user", "content": format_community(community)}],
        model=model,
        max_tokens=max_tokens,
        cache_system=True,
    )


def build_requests(
    communities: Sequence[Community], *, model: str, system: str
) -> list[LLMRequest]:
    return [build_summary_request(c, model=model, system=system) for c in summarizable(communities)]


def run_summaries(
    client: LLMClient, communities: Sequence[Community], *, model: str
) -> list[CommunitySummary]:
    """Submit the (cache-aware) batch and pair each summary with its community. PAID —
    caller gates on cost approval. Empty/refused summaries are skipped, not written."""
    system, _ = load_system_prompt()
    targets = {c.community_id: c for c in summarizable(communities)}
    requests = build_requests(communities, model=model, system=system)
    results = client.batch_complete(requests)
    out: list[CommunitySummary] = []
    for custom_id, result in results.items():
        comm_id = int(custom_id.rsplit("_", 1)[1])
        text = result.text.strip()
        if not text:
            continue
        c = targets[comm_id]
        out.append(
            CommunitySummary(
                community_id=comm_id,
                summary=text,
                size=len(c.entities),
                entity_ids=tuple(e.entity_id for e in c.entities),
            )
        )
    return out


def summary_params(summaries: Sequence[CommunitySummary]) -> list[dict[str, Any]]:
    """One row per (community, entity) so a single UNWIND both upserts the Community node and
    links its members."""
    rows: list[dict[str, Any]] = []
    for s in summaries:
        for eid in s.entity_ids:
            rows.append(
                {
                    "community_id": s.community_id,
                    "summary": s.summary,
                    "size": s.size,
                    "entity_id": eid,
                }
            )
    return rows


def write_summaries(driver: Any, summaries: Sequence[CommunitySummary]) -> None:
    """Write each summary onto its :Community node (MERGE by community id — idempotent).

    Additive, like the entity/edge load: a re-run over a *shrunk* community set leaves stale
    :Community nodes and their summaries behind. A clean rebuild (e.g. after re-extraction that
    changes community membership) should wipe :Community first — the same caveat the loader
    documents for orphaned :Entity/:IN_COMMUNITY records."""
    rows = summary_params(summaries)
    with driver.session() as session:
        for start in range(0, len(rows), 1000):
            session.run(WRITE_COMMUNITIES, rows=rows[start : start + 1000])
