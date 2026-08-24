# 8. Closed-schema knowledge graph with LLM extraction and community detection

Date: 2026-07-08

## Status

Accepted

## Context

Phase 4 builds the entity graph that powers arm 2 (graph RAG) and the agent's graph tools in
arm 5. The free retrieval milestone (Phase 2) quantified the problem the graph exists to
solve: dense recall@8 was 0.429 and all-support@8 only 0.140, with recall plateauing at 0.54
by k=50 — the multi-hop bottleneck. A bridge entity that connects two gold paragraphs is
exactly what vector similarity misses and a graph edge captures.

Several design forks had to be settled before extracting:

1. **Open vs. closed schema.** Open-vocabulary extraction ("tell me the entities and
   relations") produces near-duplicate relation labels — "is the capital of", "capital of",
   "serves as the capital" — and inconsistent entity typing. That fragments the graph:
   `graph_path` traversal can't follow an edge it can't name, and community detection splits
   on label noise rather than real structure.
2. **Local NER vs. LLM extraction.** Local NER (spaCy) is free but shallow — it tags spans,
   it doesn't extract typed relations, and it has no notion of the closed relation set.
3. **How to resolve co-referent mentions** ("Obama" / "Barack Obama" / "United States" /
   "United States of America") without an entity-linking service.
4. **Community detection algorithm** and whether to run it client-side or in the database.
5. **Cost.** Extraction touches every one of the ~30k corpus chunks — the largest single
   LLM spend in the project against a hard $28–35 total budget (ADR-006).

## Decision

**Closed schema, defined before extraction.** Five entity types (`PERSON`, `ORGANIZATION`,
`LOCATION`, `WORK`, `EVENT`) and a fixed set of ~16 directed, *typed* relation predicates
(`born_in`, `capital_of`, `member_of`, `created`, `participated_in`, …) plus one explicit
`associated_with` escape hatch. The schema lives in `graph/schema.py` and is the single
source of truth: the extraction prompt's type/relation lists are generated from it, and the
structured-output JSON schema is generated from it, so prompt and code cannot drift. A
`SCHEMA_VERSION` is part of the extraction cache key — changing the schema re-extracts.

**LLM extraction (Haiku 4.5, batched, packed), not local NER.** Haiku is the cheapest model
that reliably does typed relation extraction with structured output. Requests pack ~10
chunks each (bounded by a token budget), which amortizes the cached system prompt and cuts
request count ~10×. The system prefix (instructions + schema) is byte-stable and sent with
prompt caching, so it reads at ~0.1× after the first request in the batch. Extraction is
idempotent and resumable: each pack is one content-keyed cache entry, so an interrupted batch
resumes for free and a re-run costs $0.

**Three-tier entity resolution, type-scoped, mostly deterministic.** (1) normalized-exact
string match; (2) acronym + *unambiguous* token-containment ("USA" ↔ "United States of
America", "Obama" ⊆ "Barack Obama") — containment merges only when the short form is
contained in exactly one longer form, which preempts the classic transitive over-merge
("George Bush" and "Laura Bush" both contain "Bush", so neither merges); (3) an embedding
fallback using the same local bge-small model as retrieval, gated by a character-similarity
floor so semantically-adjacent-but-distinct names ("New York"/"New Jersey") don't merge. All
tiers are scoped within an entity type. Node ids are content hashes of the canonical key, so
the load is deterministic and idempotent.

**Leiden communities inside Neo4j via GDS**, not a client-side library. Project an
undirected, edge-count-weighted graph and run `gds.leiden.write`. Leiden over Louvain for its
guarantee against badly-connected communities — it matters because each community becomes a
retrieval unit (its summary) in the graph arm. One paid step follows: a short Haiku summary
per community (also batched, cached, salience-capped).

## Consequences

- **Connectivity over raw recall.** The closed schema trades some edge recall for a graph
  whose edges actually connect and whose communities reflect real structure. This is the
  right trade for multi-hop traversal and community summarization; it would be the wrong
  trade for open-domain relation mining.
- **Two paid boundaries, both gated.** Extraction (~30k chunks) and community summaries are
  the only spends in Phase 4; both refuse to run without `--yes` and print a projected cost
  first ([[graphscout-spend-approval]]). Resolution, load, and Leiden are free and local.
- **Provenance throughout.** Every node and edge carries the chunk ids that stated it, so a
  graph-derived answer in later phases can be traced back to corpus text.
- **Fair-arm protocol preserved.** The graph is built from the same committed corpus the
  vector arm uses; arm 2 adds graph retrieval on top of identical inputs (ADR fair-comparison
  rule), so any lift is attributable to the graph, not to a different corpus.
- **Reproducibility.** Deterministic ids + schema-versioned cache keys mean the graph
  rebuilds byte-identically from the same extraction cache.

## Alternatives considered

- **Open-schema extraction** — richer but fragmented; rejected for the connectivity reasons
  above.
- **Local spaCy NER** — free but no typed relations and no closed vocabulary; would have
  needed a separate relation-extraction step anyway. Rejected.
- **Sonnet/Opus extraction** — higher quality per chunk but multiples of the cost over 30k
  chunks; Haiku + a tight schema + structured output closes most of the gap at Haiku price.
- **Client-side Leiden (python-igraph)** — would mean exporting the whole graph to the client
  and re-importing community ids; running it in GDS keeps one system of record and avoids the
  round trip.
