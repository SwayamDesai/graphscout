# Prompts

Every prompt in GraphScout lives here as a versioned file — **never inline in code**.

Rules:

1. One file per prompt, markdown, with a short header comment stating its job and its consumers.
2. The eval harness records the content hash of every prompt used in a run. Two runs are
   only comparable if their prompt hashes match — the harness enforces this.
3. Changing `judge_rubric.md` invalidates judge calibration; the harness refuses
   cross-version comparisons until a new calibration study is recorded.
4. Prompt changes are PRs like any code change, and therefore pass through the
   eval regression gate (Phase 5+).

Files land here as their phases begin:
- `extraction.md` — entity/relation extraction (Phase 4)
- `community_summary.md` — community summaries (Phase 4)
- `agent_system.md` — orchestrator system prompt + tool guidance (Phase 5)
- `answer_baseline.md` — single-shot answer prompt for arms 1–2 (Phase 2)
- `judge_rubric.md` — the judge's grading rubric (Phase 3)
