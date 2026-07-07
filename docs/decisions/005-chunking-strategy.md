# ADR-005: Paragraph-aligned chunking with contextual prefix and small-to-big retrieval

**Status:** accepted · **Date:** 2026-07-07

**Decision:** chunks respect paragraph boundaries (recursive split only above ~400 tokens,
ablated at 256/400/512); every chunk is prefixed with `"{title} > {section}: "` before
embedding; retrieval embeds small chunks but feeds the parent paragraph to the model.

**Why:**
- MuSiQue evidence labels are paragraph-level — paragraph-aligned chunks make recall@k exact
  instead of approximate.
- The contextual prefix fixes the classic dangling-referent failure ("he founded it in 1998" —
  who? what?) at zero LLM cost — a free variant of contextual retrieval.
- Small-to-big decouples embedding granularity (precision) from generation context (coverage).

**Rejected:** fixed-size token windows (destroys paragraph semantics and metric exactness);
semantic chunking (compute cost, no expected gain on already well-structured wiki text);
LLM-generated contextual summaries per chunk (Anthropic's full contextual-retrieval recipe —
strong technique, but the title/section prefix captures most of the benefit at $0 here).
