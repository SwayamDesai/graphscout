# ADR-004: MuSiQue as benchmark and corpus source

**Status:** accepted · **Date:** 2026-07-07

**Decision:** MuSiQue (answerable + unanswerable) provides the golden eval sets AND the corpus
(expanded distractor pool: all eval-question paragraphs + seeded random sample of the full
pool, minhash-deduped, ~60k paragraphs).

**Why:**
- Published benchmark → thousands of labeled multi-hop questions with paragraph-level evidence;
  reviewers can verify numbers. Hand-labeling this ourselves would take weeks and be unauditable.
- 2–4 hop questions constructed to defeat shortcut reasoning → the agentic arm's lift is real,
  not an artifact of easy questions.
- Unanswerable subset lets us score hallucination refusal — an industrial requirement.
- Paragraph-level evidence labels make retrieval recall exact (see ADR-005).

**Rejected:** HotpotQA as primary (too easy for modern models; kept as optional secondary);
full-Wikipedia corpus (5M+ paragraphs — days of local embedding for no additional signal).
