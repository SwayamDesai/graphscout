# ADR-003: Local embeddings (bge-small) and local cross-encoder reranker

**Status:** accepted · **Date:** 2026-07-07

**Decision:** `BAAI/bge-small-en-v1.5` (384-dim, pinned revision) for embeddings and
`BAAI/bge-reranker-base` for reranking, both running locally.

**Why:** $0 at any corpus size; top-tier open models; embedding 60k paragraphs takes minutes
on Apple Silicon; pinning the model revision prevents silent index/query drift. Reranking is
the highest-ROI retrieval upgrade in production systems and costs nothing here.

**Rejected:** paid embedding APIs — recurring cost that scales with corpus size, no quality
need at this scale, and an external dependency for anyone reproducing the project.

**Consequence:** a one-command re-embed script must exist, since changing the embedding model
invalidates the entire index.
