# GraphScout — Architecture

Agentic multi-hop QA over a 60k-paragraph Wikipedia corpus (MuSiQue), built to answer one
question rigorously: **how much does each retrieval layer actually buy you, and at what cost?**

## System

```
Offline                                   Online
-------                                   ------
MuSiQue pool ─► corpus build (60k paras,  Question
               minhash dedup, seeded)        │
   │                                         ▼
   ├─► chunk (paragraph-aligned,          Agentic orchestrator (Claude tool loop)
   │    title/section prefix)               │ decompose → route per sub-question
   ├─► embed (bge-small, local)             ├─ vector_search   (hybrid + rerank)
   ├─► index: pgvector HNSW + BM25          ├─ graph_neighbors (entity hop)
   │                                        ├─ graph_path      (connect entities)
   └─► KG: Haiku extraction (closed        ├─ community_summary
        schema) → entity resolution →       └─ finish (after grounding check)
        Neo4j → Leiden communities →         │
        community summaries                  ▼
                                          Answer + evidence trail
                                             │
Eval harness ────────────────────────────────┘
  fixed-context arms: recall@k, all-support@k, EM/F1, $/q, latency
  agentic arm: evidence coverage, final-citation coverage, grounded/finished rate, EM/F1, $/q
  bootstrap CIs · versioned runs · judge scaffold · CI prompt-regression gate
Observability: Langfuse traces on every request (spans, tokens, cost per step)
```

## The three arms

| Arm | Retrieval | Answering | What it isolates |
|---|---|---|---|
| 1 baseline | dense only, top-8 | single-shot | the floor |
| 2 graph | hybrid + RRF + rerank + graph | single-shot | value of better retrieval |
| 3 agentic | agent routes across all tools | iterative + verified | value of orchestration |

**Fair-comparison protocol:** fixed-context arms share the same corpus, answer model, eval split,
and top-k context budget. The agentic arm is intentionally a different execution model: it may
gather evidence over multiple tool calls, so it is reported with `evidence_*` and `cited_*`
metrics instead of being presented as recall@k.

## Decision register

Full rationale per decision in `docs/decisions/`. Summary:

- **Benchmark:** MuSiQue (2–4 hop, shortcut-resistant; unanswerable subset scored)
- **Eval sets:** 150 dev-eval / 100 frozen test / 30 CI smoke / 10 dev slice — stratified, seeded, manifest-versioned
- **Chunking:** paragraph-aligned + title/section prefix + small-to-big; size ablated (256/400/512)
- **Retrieval:** dense (bge-small, HNSW) + BM25, RRF k=60, bge-reranker top-50→8
- **Graph:** closed schema (5 entity types, ~15 relations) defined before extraction; benchmark
  graph scopes use neutral hash sampling independent of eval labels; Haiku batch extraction with
  10-paragraph packing; entity resolution (normalized/alias/embedding-fallback); Leiden
  communities with generated summaries
- **Judge:** reference-based rubric, structured outputs, human-label calibration path
  (Cohen's κ), position-bias check, prompt-hash guarded
- **Model tiering:** Haiku (extraction) / Sonnet (dev runs, judge) / Opus (one headline run)
- **Everything versioned:** run registry records git SHA, config hash, prompt hashes, model IDs,
  and dataset version on every run — enough provenance to replay it (a `reproduce-eval`
  convenience target is planned for Phase 5, alongside the CI gate that diffs against a baseline)

## Budget (~$28–35 total; infra $0)

| Item | Est. |
|---|---|
| Graph extraction + community summaries (Haiku, batch, packed) | ~$10 |
| Full eval runs, arms 1–3 (~6 runs, batch) | ~$8 |
| Judge passes incl. calibration (Sonnet, batch) | ~$3 |
| Final headline run + judge on Opus 4.8 (once) | ~$8 |
| Dev iteration on 10-question slice | ~$3 |

Guardrails: Console spend cap; disk cache keyed by (model, prompt-hash, input-hash,
schema-version); batches only for bulk work; pre-flight cost estimate + confirmation
before any batch; live cost tracking in Langfuse.

## Pre-mortem (built-in mitigations)

1. Eval leakage → frozen test split excluded from every selection/tuning path by construction
2. Batch dies mid-run → all stages idempotent + resumable, outputs keyed by content hash
3. Cost overrun → spend cap + pre-flight estimates + cache
4. Judge drift → prompt-hash guard; rubric change invalidates calibration
5. Stale cache after prompt edits → prompt hash is part of the cache key
6. Neo4j RAM on laptop → heap capped at 2G in compose
7. Apple-Silicon embedding quirks → MPS→CPU fallback, configurable batch size
8. Near-duplicate paragraphs inflating recall → minhash dedup at corpus build
9. Unfair arm comparison → fixed-context recall and agent gathered/cited evidence reported separately;
   graph builds record whether scope was neutral or legacy gold-first
10. Irreproducibility → seeds + manifests everywhere

## Phases

0. Scaffolding (this) · 1. Corpus + hybrid index + Langfuse · 2. Baseline arm + harness v1 +
ablations (baseline locked) · 3. Judge + calibration · 4. Knowledge graph (arm 2 measured) ·
5. Agent (arm 3 measured) + CI regression gate · 6. Failure taxonomy, cost report, demo UI,
Pinecone adapter, final README tables
