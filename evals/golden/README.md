# Golden data manifests

Versioned manifests only — raw benchmark data is downloaded at ingest time and never committed.

Produced by Phase 1:
- `corpus_manifest.json` — every paragraph ID in the 60k corpus + build seed + dedup stats
- `dev_eval.json` — 150 question IDs, stratified by hop count and answerability
- `test.json` — 100 question IDs. **FROZEN**: nothing is ever tuned against this split;
  it is scored once per arm for the final README table.
- `ci_smoke.json` — 30 question IDs for the regression gate
- `dev_slice.json` — 10 question IDs for cheap development iteration

Leakage rule: corpus construction and all tuning loops read question IDs from
`dev_eval`/`ci_smoke`/`dev_slice` only. `test.json` IDs are excluded from every
selection and tuning path by construction.
