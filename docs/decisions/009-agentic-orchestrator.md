# 9. Agentic orchestrator (arm 3): tool-use loop with verified grounding

Date: 2026-07-09

## Status

Accepted

## Context

Arm 3 is the payoff of the project: an agent that decomposes a multi-hop question and routes
across retrieval tools, to be measured against the naive-vector (arm 1) and graph (arm 2)
baselines on the same benchmark. Phases 2 and 4 established what it has to work with — the
multi-hop recall bottleneck (dense recall@8 0.429), and a knowledge graph where **96% of
multi-hop gold questions have a graph path bridging their hop-groups** (measured, not assumed;
the graph is otherwise sparse — 49% isolated nodes — so the agent cannot rely on the graph
alone). The design questions:

1. **How does the model act?** A hand-written pipeline (retrieve → decide → retrieve) versus
   letting the model choose tools via the Messages API tool-use loop.
2. **What tools, and how are they described?** The routing intelligence is the whole point of
   the arm, so tool boundaries and descriptions matter as much as the implementations.
3. **How is honesty scored?** Multi-hop agents fabricate plausible bridges. We need a
   grounding signal that is checkable, not self-reported.
4. **Cost and reproducibility** against the hard budget (ADR-006): a tool loop is variable
   length and, naively, re-runs re-spend.

## Decision

**Native tool-use loop, capped.** The orchestrator (`agent/loop.py`) drives the Anthropic
Messages API tool-use cycle: the model emits `tool_use` blocks, we execute them and feed
`tool_result` blocks back, repeat until the model calls the `finish` tool or an **8-iteration
cap** is hit. The cap bounds cost and stops a stuck agent from looping. The loop is a pure
function over injected `client` and `toolbox` protocols, so it unit-tests against a scripted
fake tool-use client with zero API spend; only a real `agent_turn` costs money.

**Five tools, descriptions as routing policy** (`agent/tools.py`): `vector_search` (semantic
recall when you only have a description), `graph_neighbors` (one entity's direct typed facts),
`graph_path` (the multi-hop bridge between two entities — the thing vector search can't do),
`community_summary` (broad topical context), and `finish`. Each tool's description states when
to prefer it; that text *is* the routing policy, kept in the schema (and the versioned
`agent.md` system prompt), not hard-coded. Reused wholesale from Phase 4: the query-time
entity linker and the graph tools.

**Verified grounding, not self-reported.** Every non-`finish` tool result carries the corpus
chunk ids it drew from. The loop accumulates that provenance; when the model calls `finish`
with `supporting_chunk_ids`, the loop checks they are a **subset of the provenance actually
gathered**. An answer citing evidence no tool returned is flagged `grounded=False`
(`ungrounded_ids` names the offenders). This is a hard, checkable honesty signal the eval
scores — distinct from the model's own claim of sufficiency. `community_summary` deliberately
contributes no provenance: a cluster digest is orientation, not a citable fact.

**Cache-aware turns for free replay.** `LLMClient.agent_turn` keys the disk cache on the full
conversation prefix + tool schemas + model + sampling params. Because the tools are
deterministic, a completed trajectory replays entirely from cache — re-running the eval (or a
CI check) over unchanged inputs costs $0, and any prompt/tool edit is a clean cache miss.
Thinking is disabled for predictable cost and determinism; the model still reasons in text
before a tool call.

**Error-tolerant dispatch.** A tool that raises (bad args, entity that doesn't link) becomes
an `is_error` tool_result the model can recover from, never a crashed eval run.

## Consequences

- **The arm's lift is attributable.** Same corpus, same models, same eval set as arms 1–2
  (fair-arm protocol); the only added variable is tool routing, so any gain is the agent's.
- **Honesty is measurable.** `grounded` / `finished` / `stop` on every result let the eval
  report not just accuracy but whether the agent answered from real evidence, declined
  honestly, or ran out of budget — a richer and more defensible resume story than EM/F1 alone.
- **Reproducible and cheap to re-run.** Deterministic tools + per-turn caching mean the CI
  regression gate re-runs the smoke set without re-spending on unchanged trajectories.
- **Bounded worst case.** The iteration cap makes cost per question bounded and predictable,
  which is what let us estimate the arm's eval cost before spending.
- **Graph sparsity is designed around, not hidden.** Because the agent has `vector_search`
  alongside the graph tools, isolated-entity questions fall back to semantic search instead of
  failing — the routing turns a graph weakness into a non-issue.

## Alternatives considered

- **Hand-written retrieve→decide→retrieve pipeline** — cheaper and more predictable, but it
  *is* the graph arm with extra steps; it doesn't demonstrate agentic tool routing, which is
  the resume claim. Rejected.
- **Self-reported sufficiency only** (as arms 1–2 use) — a model saying "I'm confident" is not
  evidence it used real facts. Kept as a secondary signal; the provenance-subset check is the
  primary one.
- **No iteration cap / reflexion-style unbounded loops** — unbounded cost against a hard
  budget, and marginal benefit past a few hops on this benchmark. Rejected in favor of the
  cap; raising it is a one-line knob if the eval shows questions truncating.
- **Uncached tool loop** — simplest, but re-running the eval or CI would re-spend on identical
  trajectories. Rejected; per-turn caching is worth the key-design cost.
