# GraphScout

**Agentic multi-hop research assistant** — graph RAG + agentic retrieval over a full-article
Wikipedia corpus (~3,900 articles chunked into 30k passages), with the measurement
infrastructure production LLM teams actually run:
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

### Headline result (dev set, n=150, k=8, MuSiQue, bootstrap 95% CIs)

| Arm | recall@8 | all-support@8 | answer EM | answer F1 | $ / run |
|---|---|---|---|---|---|
| 1 · Baseline (dense, single-shot) | 0.454 [.406,.505] | 0.140 [.087,.200] | 0.080 | 0.149 | $0.82 |
| 2 · Graph RAG (hybrid → rerank → graph-expand) | 0.518 [.471,.570] | 0.220 [.160,.287] | **0.140** | 0.219 | $0.00* |
| 3 · Agentic (decompose → route → verify) | **0.838** [.798,.875] | **0.647** [.573,.720] | 0.127 | **0.231** | $9.28 |

<sub>*The graph arm's run hit a fully warm response cache. Run records:
`evals/runs/{baseline,graph,agentic}_dev_eval_20260710-*.json`, all three at git
`731d06da`, same corpus and split.</sub>

**Agentic retrieval is what closes the multi-hop gap.** Recall@8 nearly doubles over the dense
baseline (0.454 → 0.838), and *all-support@8* — every gold chunk for a question present in the
top-8, which is the metric multi-hop answering actually needs — goes from **14% to 65%**. That
is the bottleneck the single-shot arms could not touch, and it took decomposition and iteration
(6.2 tool rounds per question on average) rather than a better single query.

**And retrieval was not the binding constraint on answers.** Answer F1 moves from 0.149 to
0.231 while recall moves 0.39 points; exact match is *lower* than the graph arm (0.127 vs
0.140). Grounding holds at 0.613 and only 65.3% of agent runs finish cleanly. So the honest
reading is: the agent finds the evidence and still frequently fails to compose it into the
gold answer — the next work is answer synthesis and verification, not more retrieval. Reported
because a 2× recall headline with a flat F1 underneath it is exactly the result a portfolio is
tempted to crop.

**Cost is part of the result.** ~$0.062/question agentic vs ~$0.0055 baseline — an 11× premium
for the recall, tracked per request in Langfuse rather than estimated.

### Retrieval-only ablation (single-shot arms, free — no LLM)

| Arm | recall@8 | all-support@8 | MRR |
|---|---|---|---|
| Dense-only | 0.454 [.406,.505] | 0.140 [.087,.200] | 0.680 [.612,.742] |
| Hybrid + rerank + graph-expand | **0.506** [.458,.558] | **0.187** [.127,.253] | **0.767** [.708,.828] |

Scored as **chunk-level coverage** (a gold paragraph counts as retrieved iff any chunk covering
it lands in the top-8) over a 50-candidate pool; numbers come from committed,
provenance-stamped run records (`evals/runs/{baseline,graph}_dev_eval_20260708-*.json`, corpus
fingerprint `09ccd8fa`). Within single-shot retrieval the hybrid lift is a **ranking** win, not
a coverage win: both arms plateau at the same ~0.62 recall@50, but hybrid+rerank pulls gold
higher into the top-8 (MRR 0.68 → 0.77). Single-shot retrieval gets *all* gold chunks into the
top-8 for only **19%** of multi-hop questions — which is precisely why the agentic arm above,
at 65%, is the interesting number. See [docs/ai_interview_notes.md](docs/ai_interview_notes.md).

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
- [x] Phase 1 — full-article corpus (~3.9k articles → 30k chunks), hybrid pgvector index, Langfuse wrapper
- [x] Phase 2 — retrieval stack, eval harness, cost-aware LLM client, retrieval ablation *(answer-generation runs pending API key)*
- [x] Phase 3 — LLM-as-judge *(implemented; human calibration study pending)*
- [x] Phase 4 — knowledge graph (closed schema, entity resolution, Leiden communities)
- [x] Phase 5 — agentic orchestrator + CI regression gate *(scored: three-arm comparison above)*
- [ ] Phase 6 — failure taxonomy, cost report, demo UI, Pinecone adapter

139 unit tests pass (7 skipped: Neo4j/pgvector integration, run with the containers up).
"Implemented" above means the code and its tests exist; where a phase needs paid LLM runs to
produce numbers, that is called out rather than implied.
