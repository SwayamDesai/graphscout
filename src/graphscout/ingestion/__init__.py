"""Phase 1: corpus construction (MuSiQue pool, 60k paragraphs), chunking, embedding, indexing.

Corpus build rules (locked in docs/architecture.md):
- all paragraphs from eval-question pools + seeded random sample of the remaining pool
- minhash dedup; frozen test-split question IDs excluded from every tuning loop
- paragraph-aligned chunks with title/section prefix; manifests versioned in evals/golden/
"""
