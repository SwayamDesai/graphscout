# ADR-006: Model tiering by task criticality, under a hard ~$30 budget

**Status:** accepted · **Date:** 2026-07-07

**Decision:** route workloads across Claude tiers by criticality — Haiku 4.5 for bulk
mechanical extraction/summaries, Sonnet 5 for development eval runs and judging,
Opus 4.8 for exactly one final headline run + judge pass. All bulk work goes through the
Batches API (50% off); stable prefixes use prompt caching; every LLM output is disk-cached
by (model, prompt-hash, input-hash, schema-version) so nothing is ever paid for twice.

**Why:** total project spend lands at ~$28–35 with a 60k-paragraph corpus. Extraction quality
at Haiku tier is sufficient for closed-schema structured output; answer/judge quality matters
most exactly once — at the headline run.

**Rejected:** one frontier model for everything (~3–5× cost, no informational gain);
local 8B models for extraction (days of laptop compute for 60k paragraphs, worse structured
output reliability).

**Guardrails:** Console monthly spend cap; harness prints a pre-flight cost estimate
(count_tokens) and requires confirmation above `max_batch_cost_usd`.
