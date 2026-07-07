"""Phases 2-3: eval harness, deterministic metrics, LLM-as-judge, calibration, run registry.

Non-negotiables:
- every run records {run_id, git_sha, config_hash, prompt_versions, model_ids, dataset_version}
- bootstrap 95% CIs on headline metrics
- judge prompt hash guards comparability; changing the rubric invalidates calibration
- fair-arm protocol: identical corpus, answer model, context budget, and eval set per comparison
"""
