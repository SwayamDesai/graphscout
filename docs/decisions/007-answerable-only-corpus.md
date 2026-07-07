# ADR-007: Answerable-only evaluation (MuSiQue-Ans), unanswerable-refusal deferred

**Status:** accepted · **Date:** 2026-07-07

**Context:** The `dgslibisey/MuSiQue` Hugging Face dataset is MuSiQue-**Answerable**:
every question has a gold answer (verified: train 19,938 / validation 2,417; all
`answerable=True`; hop distribution 2/3/4). The unanswerable variants live only in
MuSiQue-Full.

**Decision:** Build the three-arm comparison on MuSiQue-Answerable. This is the standard
MuSiQue evaluation setting reported in the literature, and it keeps EM/F1 well-defined for
every question. The `answerable` field is carried through the record schema and split
manifests so a MuSiQue-Full unanswerable subset can be added later without reshaping data.

**Consequence:** Hallucination-refusal scoring on unanswerable questions is deferred to a
possible Phase 6 extension (load MuSiQue-Full, add an `unanswerable` stratum). The agent's
grounding/self-verification step still exists and is still valuable — it prevents unsupported
claims on answerable questions — but we do not claim an unanswerable-refusal metric until the
data supports it.

**Corpus construction (settled here):** eval questions are drawn from the validation split,
stratified by hop count. The corpus is the exact-deduplicated union of (a) *all* paragraphs
from the selected eval questions — guaranteeing every gold supporting paragraph is present —
plus (b) a seeded random sample of paragraphs from other questions (validation remainder +
train, used only as a distractor source, never evaluated) until ~60k unique paragraphs remain
after MinHash near-duplicate removal. Near-duplicate removal never drops a gold-supporting
paragraph (they are protected), so retrieval recall stays exact.
