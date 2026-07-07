# ADR-002: pgvector (local) over a managed vector DB

**Status:** accepted · **Date:** 2026-07-07

**Decision:** Postgres + pgvector in Docker is the default vector store, with HNSW indexing.

**Why:**
- Hybrid retrieval (dense + BM25) lives in one system with one query layer and shared metadata.
- Reproducibility: `docker compose up && make demo` works for any reviewer — no accounts or keys.
- Eval runs fire bursts of hundreds of queries; local storage has no rate limits.
- No free-tier expiry/idle-pause risk; the project works identically in two years.

**Rejected:** Pinecone as default — free tier fits this corpus, but splits hybrid retrieval
across two systems, adds an account dependency for reviewers, and pauses idle indexes.

**Consequence:** a `PineconeVectorStore` adapter behind the same `Retriever` protocol is
planned as Phase 6 polish, demonstrating storage abstraction and managed-VDB integration.
