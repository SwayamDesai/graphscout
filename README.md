# GraphScout

**Agentic multi-hop research assistant** — graph RAG + agentic retrieval over a 60k-paragraph
Wikipedia corpus, with the measurement infrastructure production LLM teams actually run:
a versioned eval harness, a calibrated LLM-as-judge, full request tracing, and a CI gate
that blocks quality regressions.

> Total infrastructure cost: **$0** (local pgvector, Neo4j, embeddings, reranker, Langfuse,
> GitHub Actions). Total LLM spend: **~$30**, via model tiering, batch processing, prompt
> caching, and response caching — tracked per-request in Langfuse.

## The question this project answers

Multi-hop questions ("Which university did the founder of the company that acquired DeepMind
attend?") break naive RAG. GraphScout measures — with confidence intervals — exactly how much
each fix buys:

| Arm | Retrieval | Answering |
|---|---|---|
| 1 · Baseline | dense vector, top-k | single-shot |
| 2 · Graph RAG | hybrid (dense+BM25+RRF) → rerank → knowledge graph | single-shot |
| 3 · Agentic | agent routes across vector/graph/community tools | decompose → iterate → verify |

Headline results table lands here after Phase 5. Metrics: retrieval recall@k, answer F1,
hop coverage, judge-scored faithfulness, $/question, p50 latency — each with bootstrap 95% CIs.

### Early retrieval finding (dev set, n=150, free — no LLM)

| Arm | recall@8 | all-support@8 | MRR |
|---|---|---|---|
| Dense-only | 0.429 [.383,.477] | 0.140 | 0.659 |
| Hybrid + rerank | 0.417 [.373,.466] | 0.120 | 0.673 |

Both arms scored on top-8 paragraphs from a comparable 50-candidate pool; numbers come from
committed, provenance-stamped run records (`evals/runs/{baseline,graph}_dev_eval_*.json`).
Single-shot retrieval gets *all* gold paragraphs into the top-8 for only **14%** of
multi-hop questions, and recall plateaus at ~0.54 even at k=50 — quantifying the multi-hop
bottleneck that the graph and agentic arms are built to close. (Reranking lifts precision@1
but not multi-hop recall — it optimizes relevance to the surface question, not coverage of
the reasoning chain.) See [docs/ai_interview_notes.md](docs/ai_interview_notes.md).

## Stack

Python 3.12 · FastAPI · Claude API (Haiku/Sonnet/Opus tiered, Batches, prompt caching) ·
pgvector (HNSW) + BM25 hybrid · bge-small embeddings + bge-reranker (local) · Neo4j + Leiden
communities · Langfuse · MuSiQue benchmark · GitHub Actions.

## Quickstart

```bash
# prerequisites: Docker Desktop, uv (https://docs.astral.sh/uv/)
cp .env.example .env          # add your ANTHROPIC_API_KEY
make up                       # postgres+pgvector, neo4j
make install                  # deps
make check                    # lint + typecheck + tests
```

## Repo map

```
src/graphscout/   ingestion · retrieval · graph · agent · evals · observability · api
prompts/          every prompt, versioned + hash-tracked (never inline in code)
configs/          base + one YAML per eval arm — the diff IS the experiment
evals/golden/     dataset manifests (frozen test split; leakage rules documented)
docs/             architecture.md · decisions/ (ADRs) · ai_interview_notes.md
```

## Status

- [x] Phase 0 — scaffolding, standards, CI, ADRs
- [x] Phase 1 — 60k-paragraph corpus, hybrid pgvector index, Langfuse wrapper
- [x] Phase 2 — retrieval stack, eval harness, cost-aware LLM client, retrieval ablation *(answer-generation runs pending API key)*
- [ ] Phase 3 — LLM-as-judge + human calibration study
- [ ] Phase 4 — knowledge graph (closed schema, entity resolution, communities)
- [ ] Phase 5 — agentic orchestrator + CI regression gate
- [ ] Phase 6 — failure taxonomy, cost report, demo UI, Pinecone adapter
