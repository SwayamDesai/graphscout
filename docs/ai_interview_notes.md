# AI Engineering Interview Notes — GraphScout

Maintained per phase. Each entry: what was built, why that way, and the classic failure
modes the design preempts — i.e., the answers to the interview questions this project invites.

---

## Phase 0 — Scaffolding & Standards

### What was built
Monorepo with `src/` layout, uv-pinned deps, strict mypy + ruff + pre-commit, Docker Compose
(pgvector, Neo4j with capped heap + GDS), typed pydantic-settings config, versioned prompt
directory, golden-data manifest structure, CI (lint/type/test), ADRs 001–006.

### Interview-ready concepts

**Q: Why do prompts live in files, not code?**
Prompts are behavior-defining artifacts, like schema migrations. Files give them diffs, code
review, and content hashes. The harness records prompt hashes per run — two runs are only
comparable if their prompts match. Inline prompts make silent behavior drift invisible.

**Q: Why define a `Retriever` protocol before writing any retriever?**
The project's core claim is a three-arm comparison. If arms share an interface, an experiment
is a config swap and the comparison is credible; if each arm is bespoke code, differences may
come from implementation details rather than the strategy under test.

**Q: Why is the test split "frozen" and what goes wrong otherwise?**
Tuning against your test set leaks information — scores keep "improving" without the system
getting better (Goodhart's law). Classic LLM-project failure: iterating prompts against the
same 50 questions you report. Fix: tune on dev-eval only; score test once per arm at the end.

**Q: Why model tiering instead of one good model?**
Cost scales with tokens × price-per-token. Extraction is high-volume/low-difficulty (Haiku);
judging and final answers are low-volume/high-stakes (Sonnet/Opus). Tiering cut projected cost
~5× with no loss where quality matters. Production teams do exactly this.

**Q: Why 12-factor config (env vars + typed settings)?**
Secrets never enter git; the same code runs locally and in CI with different env; pydantic
validates config at startup so misconfiguration fails fast and loudly, not mid-batch-job.

**Q: Why cap Neo4j's heap in compose?**
Unbounded JVM heap on a laptop starves everything else (embedding jobs, Docker itself).
Resource limits are an ops habit, not an afterthought.

### Failure modes preempted in this phase
- Silent prompt drift → prompt files + hash recording
- Eval leakage → split manifests with a frozen test set, designed before any model call
- Cost blowout → tiering + cache + spend-cap guardrails designed in from day 0
- Irreproducible results → seeds + manifests + versioned run registry in the design

---

## Phase 1 — Corpus, Chunking & Hybrid Index

### What was built
MuSiQue loader (content-addressed paragraphs), 60,000-paragraph corpus builder with
gold-evidence protection + MinHash near-dup removal, stratified leakage-safe splits,
paragraph-aligned chunker with contextual prefix + small-to-big, local bge-small embedder
(MPS→CPU fallback), pgvector index (HNSW dense + Postgres FTS lexical), and a no-op-safe
Langfuse tracing wrapper. Verified corpus: 60,000 paragraphs, 3,846 eval-question paragraphs
protected from dedup (all paragraphs of the 250 eval questions — their ~2-4-per-question
gold-supporting subset is always among them), 1,256 near-duplicates removed.

> **Superseded (Phase 1b — full-article migration).** MuSiQue's stock corpus is *pre-chunked*
> gold paragraphs, so the chunker was never truly exercised and retrieval was easier than
> production. Rebuilt on **~3.9k full Wikipedia articles** (fetched via the MediaWiki API,
> `~7.8` chunks/article → 30k chunks). Gold paragraphs now map to their *covering chunk(s)* and
> scoring is chunk-level coverage (see Phase 2). This is strictly harder and production-realistic
> — the chunking + covering-map logic is now on the critical path. Recall ceiling is still 1.0
> via fallback-chunk injection for uncovered gold.

### Interview-ready concepts

**Q: Why are paragraph IDs content hashes instead of sequential?**
The same Wikipedia paragraph appears under many MuSiQue questions. A content hash
(`sha1(normalized title + text)`) collapses them to one corpus entry, so a question's gold
supporting paragraph maps to exactly one corpus ID — which makes retrieval recall *exact*
rather than approximate. It also makes the whole build idempotent: re-running produces
identical IDs, so inserts dedupe naturally.

**Q: How do you guarantee the corpus doesn't accidentally make retrieval trivial or impossible?**
Two-sided: (1) every eval question's paragraphs go in first and are *protected* from near-dup
removal, guaranteeing the evidence is always retrievable — otherwise recall would be capped
below 100% for reasons unrelated to the retriever. (2) 60k distractors from other questions
make it genuinely hard. Near-dup removal (MinHash/LSH, 0.85) stops a near-copy of the gold
paragraph from inflating recall, but never drops the gold paragraph itself.

**Q: Why hybrid (dense + lexical) instead of just embeddings?**
Dense embeddings blur exact strings — entity names, dates, IDs ("Leipzig 1813"). BM25-style
lexical matching nails those. Multi-hop questions hinge on exact entity names, so fusing both
(RRF, Phase 2) beats either alone. Keeping both in Postgres means one query layer, one metadata
store — the ADR-002 reproducibility argument.

**Q: What is small-to-big retrieval and why use it?**
Embed a *small* unit (precise matching) but hand the LLM the *parent* paragraph (enough context
to answer). Decouples retrieval granularity from generation context — you don't have to choose
between precise matching and sufficient context.

**Q: Why inject the token counter into the chunker?**
So chunking logic is unit-testable with a trivial word counter (no tokenizer/model dependency
in CI), while production passes the embedding model's real subword tokenizer for exact size
decisions. Dependency inversion applied to a data-pipeline component.

**Q: Why is observability a no-op when keys are unset?**
Observability must never be load-bearing for correctness. If Langfuse isn't configured (CI,
a fresh clone), spans silently no-op and the pipeline runs unchanged. Tracing is an overlay,
not a dependency.

### Failure modes preempted in this phase
- Recall artificially capped → gold paragraphs protected from dedup
- Recall artificially inflated → MinHash near-dup removal of distractors
- Port collisions with other local stacks → non-default host ports (5433/7688/7475)
- Apple-Silicon device breakage → MPS→CPU auto-fallback
- Interrupted ingest wasting work → deterministic builds + ON CONFLICT DO NOTHING inserts

---

## Phase 2 — Retrieval Stack & Eval Harness

### What was built
Composable retrieval (dense pgvector/HNSW, Postgres-FTS lexical, RRF fusion, bge-reranker
cross-encoder, hybrid), deterministic metrics (recall@k, all_support@k, MRR, EM, token-F1)
with bootstrap CIs, a cached + cost-aware Claude client (disk cache, count_tokens pre-flight,
Batches API), single-shot answer generation with schema-constrained output, and a scored
harness that writes versioned run records with full provenance. Retrieval numbers were
locked on the 150-question dev set — for free, before any generation spend.

### The headline retrieval finding (full-article corpus, dev_eval, n=150, k=8)
| Arm | recall@8 | all_support@8 | MRR |
|---|---|---|---|
| Dense-only | 0.454 [.406,.505] | 0.140 [.087,.200] | 0.680 [.612,.742] |
| Hybrid + rerank + graph-expand | 0.506 [.458,.558] | 0.187 [.127,.253] | 0.767 [.708,.828] |

Recall sweep — dense: @5 .413 → @8 .454 → @20 .544 → @50 .628; hybrid: @5 .471 → @8 .506 →
@20 .581 → @50 .624.

Scoring is **chunk-level coverage**: the corpus is ~3.9k full Wikipedia articles chunked into
30k passages, and a gold MuSiQue paragraph counts as retrieved iff any chunk *covering* it
(content-word overlap ≥ 0.4) is in the top-k. 51 fallback chunks were injected for gold
paragraphs no chunk covered, so the recall ceiling stays 1.0 and a miss is always the
retriever's fault, never the mapping's. Both arms draw from a comparable 50-candidate pool.
Numbers are read from committed run records under `evals/runs/` (corpus fingerprint
`09ccd8fa`), each carrying git SHA, config hash, and model ids — reproducible, not just prose.

### Interview-ready concepts

**Q: Hybrid+rerank+graph-expand beats dense by ~5 pts recall@8. Where does the lift come from —
finding more evidence, or ranking it better?** Ranking, almost entirely. Look at the sweep:
both arms converge to the *same* ~0.62 recall@50, so neither finds materially more gold across
a wide pool — but the hybrid arm pulls what it finds higher into the top-8 (MRR 0.68 → 0.77,
recall@8 .454 → .506). A cross-encoder optimizes relevance to the *surface* question, which is
great for precision on the first hop; it can't manufacture coverage of later-hop evidence that
the surface query never expresses. So hybrid buys a real but bounded win, and the remaining gap
is a *coverage* problem — the quantified motivation for the agentic arm, which retrieves per
*decomposed sub-question* instead of once for the whole chain.

**Q: What does all_support@8 tell you?**
Only ~19% of questions get *every* gold chunk into the top-8 from one query (dense: 14%,
hybrid: 19%) — so ~80% are un-answerable by construction with single-shot RAG, no matter how
good the generator is. This isolates the bottleneck as retrieval, not generation, and predicts
where the agent's lift will come from.

**Q: The recall sweep plateaus at ~0.62 even at k=50. So?**
Two regimes: evidence that's *findable but low-ranked* (recall climbs .41→.63 as k grows —
iterative retrieval can recover it) and evidence that's *effectively unreachable* from the
full question (~38% still missing at k=50). The first regime motivates agentic re-querying;
the second motivates graph RAG (reach it via entity connections, not lexical/semantic match).

**Q: Why measure retrieval before spending anything on generation?**
Retrieval recall vs gold paragraphs needs no LLM — it's free. Locking the retrieval ceiling
first tells you the maximum answer quality any generator could achieve on this pipeline, and
whether a disappointing end-to-end number is a retrieval or a generation problem. Cheap
diagnosis before expensive runs.

**Q: How does the harness stop you overspending?**
A full run calls count_tokens on every uncached request, multiplies by batch-discounted
pricing, prints the projection, and refuses to call the API unless `--yes` is passed. Cached
requests (keyed by model+prompt+input+schema) are excluded from the estimate and never
re-billed. Cost is a first-class, enforced constraint, not an afterthought.

**Q: Why RRF instead of weighting dense and lexical scores?**
Dense cosine (~0–1) and ts_rank (unbounded) live on different scales; a weighted sum needs
tuning and is brittle. RRF uses *ranks*, not scores, so it fuses heterogeneous rankers with
no tuning — a document ranked highly by either method surfaces. k=60 is the standard constant.

### Failure modes preempted in this phase
- Comparing runs that aren't comparable → provenance (git SHA, prompt/config hashes) on every record
- Spending on a re-run that didn't change → content-addressed disk cache
- Silent overspend → count_tokens pre-flight + `--yes` gate
- Flattering-but-fragile point estimates → bootstrap CIs on every metric
- Scale-mismatch fusion bugs → rank-based RRF instead of score weighting
