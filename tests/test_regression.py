"""Regression-gate logic: prompt-drift detection and metric-regression comparison (pure)."""

from graphscout.evals.regression import (
    Drift,
    Regression,
    current_prompt_hashes,
    load_manifest,
    metric_regressions,
    prompt_drift,
)


def test_prompt_drift_detects_changed_added_removed() -> None:
    manifest = {"a.md": "h1", "b.md": "h2", "gone.md": "h3"}
    current = {"a.md": "h1", "b.md": "CHANGED", "new.md": "h4"}
    drift = prompt_drift(current, manifest)
    assert Drift("b.md", "changed") in drift
    assert Drift("new.md", "added") in drift
    assert Drift("gone.md", "removed") in drift
    assert Drift("a.md", "changed") not in drift  # unchanged -> no drift


def test_no_drift_when_hashes_match() -> None:
    m = {"a.md": "h1", "b.md": "h2"}
    assert prompt_drift(dict(m), m) == []


def test_committed_manifest_matches_repo_prompts() -> None:
    # The real gate: the checked-in manifest must match the repo's prompts (else CI fails).
    assert prompt_drift(current_prompt_hashes(), load_manifest()) == []


def test_metric_regression_flags_drop_beyond_tolerance() -> None:
    base = {"recall": 0.50, "f1": 0.40, "em": 0.30}
    cur = {"recall": 0.47, "f1": 0.395, "em": 0.30}  # recall -0.03 (beyond), f1 -0.005 (within)
    regs = metric_regressions(base, cur, tolerance=0.02)
    assert [r.metric for r in regs] == ["recall"]
    assert regs[0] == Regression("recall", 0.50, 0.47, -0.03)


def test_metric_regression_respects_lower_is_better() -> None:
    base = {"iterations": 4.0}
    cur = {"iterations": 6.0}  # more iterations = worse
    regs = metric_regressions(base, cur, tolerance=0.5, lower_is_better=frozenset({"iterations"}))
    assert [r.metric for r in regs] == ["iterations"]


def test_metric_regression_skips_missing_and_improvements() -> None:
    base = {"recall": 0.50, "only_in_base": 0.9}
    cur = {"recall": 0.55}  # improved; only_in_base absent
    assert metric_regressions(base, cur, tolerance=0.02) == []
