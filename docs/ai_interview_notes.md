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

## Phase 4 — Knowledge Graph (closed schema, extraction, resolution, communities)

**Q: Why a closed schema instead of open-vocabulary extraction?**
Open extraction produces near-duplicate relation labels — "is the capital of" / "capital of"
/ "serves as capital" — and inconsistent entity typing. That fragments the graph: `graph_path`
traversal can't follow an edge it can't name, and community detection splits on label noise.
A fixed enum of 5 entity types + ~16 *typed* predicates trades a little edge recall for a
graph whose edges actually connect. The schema is defined in one module and the extraction
prompt's type/predicate lists AND the structured-output JSON schema are both generated from
it, so prompt and code can't drift; a `SCHEMA_VERSION` is part of the extraction cache key,
so changing the schema re-extracts rather than silently mixing versions.

**Q: Haiku extraction vs. local NER (spaCy)? You said no local NER.**
Local NER tags spans; it doesn't extract *typed relations* and has no notion of a closed
relation set — I'd need a separate relation-extraction step anyway. Haiku 4.5 is the cheapest
model that does typed relation extraction with structured output. Cost is controlled by
packing ~10 chunks per request (amortizes the cached system prompt, ~10× fewer requests),
prompt-caching the stable schema prefix (~0.1× reads after the first request), and the batch
discount.

**Q: What did the cost projection get wrong, and how did you catch it?**
The first pre-flight guessed ~900 output tokens/pack and put the full 30k-chunk corpus at
~$15. A 100-chunk smoke measured the *real* rate at ~2,900 output tokens/pack (entity-dense
Wikipedia produces a lot of JSON), which makes the full corpus ~$30 — 2× the guess. Output
tokens dominate here (Haiku is $1/$5 per M in/out), so an output-token error scales the whole
bill. Fix: replace the assumption with the measured constant and re-project; the pre-flight
now matches actual billing to the cent. Lesson for the resume: *calibrate cost models on a
measured smoke before authorizing the full run* — the estimate is only as good as its
tokens-per-request assumption. I then scoped the real run to a **gold-article-first floor**
(every chunk of every gold-evidence article, ~5.3k chunks ≈ $6, 100% eval coverage) instead
of the full corpus, since chunks beyond the gold floor only add distractor coverage, not
answerability.

**Q: You were asked to try a free open-weight model instead of Haiku. What happened?**
I ran gpt-oss-120b (free via Groq, schema-constrained JSON) over the *same* 100 gold chunks
Haiku had already done, and diffed. Entities were close (1,017 vs 1,079, ~94%). The decisive
gap was relation *quality*: on spot-checked chunks Haiku's edges were 86% specifically-typed
(`member_of`, `located_in`, `founded`) vs Groq's 35% — Groq fell back to the generic
`associated_with` catch-all 65% of the time, and on one chunk emitted zero relations where
Haiku found five good ones. Since the whole graph arm is about *typed* multi-hop traversal
(`graph_path` routes on predicates), a graph that's mostly `associated_with` would understate
graph RAG's real lift. Verdict: keep Haiku for extraction; the ~$6 gold-floor is worth it over
free-but-worse. The point for interviews is the *method* — I measured the quality delta on a
shared gold sample rather than assuming it.

**Q: How does entity resolution avoid the classic transitive over-merge?**
Three tiers, cheapest/highest-precision first, all scoped within an entity type: (1)
normalized-exact string match; (2) acronym + *unambiguous* token-containment; (3) an
embedding fallback (same local bge-small as retrieval) gated by a character-similarity floor.
The containment rule is the interesting one: "Obama" ⊆ "Barack Obama" merges, but "Bush" is
contained in both "George Bush" and "Laura Bush", so it's *ambiguous* — merging it would
transitively fuse George and Laura into one node. The guard: a short form merges only when it
is contained in exactly one longer form. The char-similarity gate on the embedding tier
rejects semantically-adjacent-but-distinct names ("New York" / "New Jersey" embed close but
are string-distant). Node ids are content hashes of the canonical key, so the load is
deterministic and order-independent → idempotent re-loads.

**Q: Why Leiden, and why run it inside the database?**
Leiden over Louvain because Louvain can produce internally-disconnected communities; Leiden
guarantees connected ones — which matters because each community becomes a *retrieval unit*
(its summary) in the graph arm, and a disconnected "community" makes for an incoherent
summary. It runs in Neo4j via the GDS plugin rather than a client-side igraph so there's one
system of record and no export/re-import round trip; the projection is undirected and weighted
by edge support count.

**Q: You have two paid steps in one pipeline. How is spend gated?**
The build CLI is staged: `estimate` (free — projects cost and stops), `extract` (paid),
`graph` (free — resolve + load + Leiden), `summarize` (paid). Paid stages refuse to run
without `--yes` and print a projected cost first. The free `graph` stage additionally asserts
that every extraction pack is already cached before it runs — if anything is uncached it
aborts rather than silently submitting a batch, so a "free" command can never spend.

**Q: A pack got truncated at max_tokens. How do you recover without re-billing the batch?**
A response that stops on `max_tokens` is partial JSON; the parser drops it (never raises) and
`run_extraction` skips it — but it's *cached with its stop_reason*, so a plain re-run keeps
skipping it, and raising the global `max_tokens` would change every cache key and re-bill the
whole batch. The fix is a targeted `repair` step: find packs cached as truncated, re-issue
*only those* as single calls at a higher `max_tokens`, and write the good response back under
the *original* request's cache key — so the unchanged `graph` build then serves the full
extraction. It's idempotent (a now-complete pack is no longer truncated) and gated by `--yes`
(one tiny call per truncated pack). This makes the whole pipeline reproducible from the CLI
(`extract → repair → graph`) instead of a one-off hand patch.

**Q: How did you confirm the graph is actually usable for multi-hop, not just big?**
Measured, not assumed. The graph is sparse overall (~49% of nodes isolated — single-mention
entities with no typed co-occurring relation; avg degree ~1.1), but that's expected from
intra-chunk relation extraction and doesn't matter if the *eval-relevant* entities connect.
Two checks: (1) WCC shows one giant component of ~13.4k nodes holding the reasoning core, not
fragments; (2) the decisive test — for real multi-hop gold questions, do entities from the two
hop-groups connect by a graph path? **96%** did, usually by a direct 1-hop bridge (e.g.
"Huyton → part_of → Merseyside"). That 96% is the honest ceiling on graph RAG's contribution
for this benchmark, and I have it *before* spending a dollar on the agent.

### Failure modes preempted in this phase
- Graph fragmentation from label noise → closed, typed schema generated from one source of truth
- Prompt/schema drift → extraction prompt + JSON schema both generated from schema.py; SCHEMA_VERSION in cache key
- Transitive entity over-merge ("George/Laura Bush") → containment merges only when unambiguous (exactly one superset)
- Semantic-but-wrong merges ("New York"/"New Jersey") → character-similarity gate on the embedding tier
- One malformed model response killing a 30k-chunk batch → defensive parser drops bad rows, never raises
- Dangling edges → relations resolved only when both endpoints resolve, self-loops dropped post-merge
- Duplicate nodes on re-load → MERGE on content-hash ids; idempotent (verified against live Neo4j)
- Disconnected communities → Leiden (not Louvain)
- Accidental spend on a "free" command → graph stage aborts unless extraction is fully cached
- Silent coverage loss from a truncated pack → `repair` re-issues just those at higher max_tokens, overwriting the original cache key (idempotent, CLI-reproducible)
- Assuming the graph is good → measured 96% multi-hop bridge coverage on real gold questions before building the agent
- A destructive integration test wiping the real dev graph → IT fixtures now `_skip_if_populated` (refuse to `DETACH DELETE` when >100 entities exist); recovered free from the disk cache (`build graph` re-runs resolution/load/Leiden at $0). Lesson: a test that mutates shared state must fail safe, and content-addressed caches make the built artifact cheap to reconstruct.

## Phase 5 (in progress) — Agentic orchestrator (arm 3)

### What was built
- `agent/graph_tools.py`: the agent's typed view of the graph — `link_entity` (query-time
  mention→node), `graph_neighbors`, `graph_path`, `community_summary` — with provenance chunk
  ids on every result for the grounding check. Pure row→dataclass mappers are separated from
  the driver (unit-tested without a DB); a `GRAPHSCOUT_NEO4J_IT`-guarded integration test drives
  the real graph.
- `agent/tools.py`: the 5 tool **schemas** the model sees (descriptions = routing policy) and a
  `Toolbox` that dispatches a call to the graph tools / vector search and returns rendered text
  + provenance.
- `llm/client.py::agent_turn`: one cache-aware tool-use turn (keyed on the full conversation +
  tool schemas → deterministic replay of a completed trajectory for $0).
- `agent/loop.py`: the orchestration loop — decompose → route → self-verify → `finish`, with an
  8-iteration cap, error-tolerant dispatch, billed-token accounting, and Langfuse spans. A pure
  function over injected client/toolbox protocols → unit-tested with a scripted fake client, no
  API spend. `agent/runner.py` assembles live resources + the versioned prompt into `.answer()`.
- ADR-009 records the design.

### Interview-ready concepts
**Q: How does the agent actually "act" — a hand-written pipeline or a tool-use loop?**
A native Messages-API tool-use loop: the model emits `tool_use` blocks, the loop runs them and
feeds `tool_result` blocks back, until it calls `finish` or hits an 8-iteration cap. A
hand-written retrieve→decide→retrieve pipeline would just be the graph arm with extra steps — it
wouldn't demonstrate *routing*, which is the arm's whole claim. The cap bounds cost (so I could
estimate the arm's eval cost before spending) and stops a stuck agent from looping.

**Q: Multi-hop agents fabricate plausible bridges. How do you score honesty?**
Verified grounding, not self-report. Every tool result carries the corpus chunk ids it drew
from; the loop accumulates that provenance, and when the model calls `finish` with
`supporting_chunk_ids`, I check they're a *subset* of what the tools actually returned. An answer
citing evidence no tool produced is flagged `grounded=False` with the offending ids named. That's
a hard, checkable signal — distinct from the model asserting "I'm confident." `community_summary`
deliberately contributes no provenance (a cluster digest is orientation, not a citable fact).

**Q: A variable-length tool loop sounds expensive and non-reproducible. How do you control that?**
`agent_turn` keys the disk cache on the full conversation prefix + tool schemas + model + sampling
params. The tools are deterministic, so a completed trajectory replays entirely from cache —
re-running the eval or the CI gate over unchanged inputs costs $0, and any prompt/tool edit is a
clean cache miss. Thinking is disabled for predictable cost and determinism (the model still
reasons in text before a call). Plus the iteration cap makes worst-case cost per question bounded.

**Q: What happens when the model calls a tool with bad arguments?**
The failure becomes an `is_error` tool_result the model can read and recover from, never a crashed
eval run — one bad call in question 73 can't kill a 150-question batch. Same defensive posture as
the extraction parser.

### Failure modes preempted in this phase (orchestrator)
- Agent that can't demonstrate routing → real tool-use loop over 4 differentiated tools, not a fixed pipeline
- Fabricated evidence → `finish` citations verified ⊆ gathered provenance; ungrounded ids surfaced and scored
- Unbounded cost / infinite loops → hard 8-iteration cap, billed-token accounting per run
- Re-spending on unchanged eval re-runs → per-turn cache keyed on full history + tools (deterministic replay)
- A bad tool call crashing the batch → errors returned to the model as tool_results, not raised

---

### (Earlier) Graph tools for the agent

### Interview-ready concepts
**Q: The agent speaks in free-text mentions; how do you link "the US" to a node at query time?**
Same precedence as the offline resolver but index-backed: a `norm_name` property (lowercased,
articles dropped) written by the loader + indexed, so linking is O(matches) not a scan. Tiers:
normalized-exact → alias/acronym → whole-token contains. Two precision bugs I caught in
testing: (1) a naive `CONTAINS` matched "us" inside "r**us**sia" — fixed by requiring
whole-token boundaries and a min length; (2) short mentions must not trigger the fuzzy tier at
all. "the US" now links correctly via the alias tier to United States.

**Q: `graph_path` returned a chain with a self-loop ("London → London"). Bug?**
Rendering bug, caught in a smoke test. A shortest path is simple (no repeated nodes), but edges
can point *against* traversal order, and my first renderer built the chain from each edge's
semantic subject/object instead of the path's node order — which fabricated a repeat. Fix:
carry traversal-order node ids + a per-hop `forward` flag (computed by comparing `startNode`
id, not name, so duplicate display names never flip direction), and render along traversal
order with real directional arrows. The unit test encodes the exact regression (a backward
edge + two nodes sharing a display name).

### Failure modes preempted in this phase
- Mention-linking over-match ("us" ⊆ "Russia") → whole-token boundary + min-length gate on the fuzzy tier
- Wrong evidence chains from path rendering → reconstruct direction by node id, render in traversal order
- Tools that only work with a live DB → pure mappers extracted and unit-tested; DB path behind an IT guard
