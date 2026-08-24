"""Regression gate: prompts can't silently drift, and metrics can't silently regress.

Two checks, matching the project's "an eval number is only comparable if its provenance
matches" discipline:

- **Prompt drift** (free, CI-runnable, no infra): every file in `prompts/` is hashed into a
  committed manifest (`evals/baselines/prompt_manifest.json`). If an edit changes a hash
  without the manifest being refreshed, the gate fails — forcing the author to re-run the
  affected eval and refresh the baseline, so a prompt change never merges without
  re-validation. This is the CI-safe half: it needs no database or API, just file hashes.

- **Metric regression** (pure comparison, used by the paid eval gate): a fresh run's metrics
  vs a committed baseline within a tolerance band. A drop beyond tolerance is a regression.
  The comparison is a pure function so it unit-tests without a run; wiring it to a live eval
  is the paid `eval-gate` job.

    uv run python -m graphscout.evals.regression --check-prompts     # CI gate (free)
    uv run python -m graphscout.evals.regression --update-manifest   # after an intended edit
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from graphscout.evals.provenance import hash_text

REPO_ROOT = Path(__file__).resolve().parents[3]
PROMPTS_DIR = REPO_ROOT / "prompts"
MANIFEST_PATH = REPO_ROOT / "evals" / "baselines" / "prompt_manifest.json"

# A regression must clear noise (bootstrap CI width) before it fails the gate. Tune per metric
# if needed; a single band keeps the default gate simple.
DEFAULT_TOLERANCE = 0.02


def current_prompt_hashes() -> dict[str, str]:
    """Hash every prompt file (sorted, stable) — the same short sha256 the run records use."""
    return {p.name: hash_text(p.read_text()) for p in sorted(PROMPTS_DIR.glob("*.md"))}


def load_manifest() -> dict[str, str]:
    if not MANIFEST_PATH.exists():
        return {}
    return json.loads(MANIFEST_PATH.read_text())  # type: ignore[no-any-return]


def write_manifest(hashes: dict[str, str]) -> Path:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    return MANIFEST_PATH


@dataclass(frozen=True)
class Drift:
    name: str
    kind: str  # "changed" | "added" | "removed"


def prompt_drift(current: dict[str, str], manifest: dict[str, str]) -> list[Drift]:
    """Prompts whose hash differs from (or is missing / new vs) the committed manifest."""
    drift: list[Drift] = []
    for name, h in current.items():
        if name not in manifest:
            drift.append(Drift(name, "added"))
        elif manifest[name] != h:
            drift.append(Drift(name, "changed"))
    for name in manifest:
        if name not in current:
            drift.append(Drift(name, "removed"))
    return sorted(drift, key=lambda d: d.name)


@dataclass(frozen=True)
class Regression:
    metric: str
    baseline: float
    current: float
    delta: float  # current - baseline (negative = worse)


def metric_regressions(
    baseline: dict[str, float],
    current: dict[str, float],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    lower_is_better: frozenset[str] = frozenset(),
) -> list[Regression]:
    """Metrics that dropped beyond `tolerance` vs the baseline. For `lower_is_better` metrics
    (e.g. latency, iterations) the sign flips. Metrics absent from either side are skipped —
    a missing metric is a coverage question, not a regression."""
    out: list[Regression] = []
    for name, base in baseline.items():
        if name not in current:
            continue
        cur = current[name]
        worse = (cur > base + tolerance) if name in lower_is_better else (cur < base - tolerance)
        if worse:
            out.append(Regression(name, base, cur, round(cur - base, 4)))
    return out


def _check_prompts() -> int:
    drift = prompt_drift(current_prompt_hashes(), load_manifest())
    if not drift:
        print("prompt manifest: OK (no drift)")
        return 0
    print("PROMPT DRIFT — a prompt changed without refreshing its baseline:", file=sys.stderr)
    for d in drift:
        print(f"  - {d.name}: {d.kind}", file=sys.stderr)
    print(
        "\nRe-run the affected eval to confirm no regression, then refresh with "
        "`python -m graphscout.evals.regression --update-manifest`.",
        file=sys.stderr,
    )
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="GraphScout regression gate")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check-prompts", action="store_true", help="fail on prompt drift (CI)")
    group.add_argument(
        "--update-manifest", action="store_true", help="record current prompt hashes as baseline"
    )
    args = parser.parse_args()
    if args.update_manifest:
        path = write_manifest(current_prompt_hashes())
        print(f"Wrote prompt manifest -> {path}")
        return 0
    return _check_prompts()


if __name__ == "__main__":
    raise SystemExit(main())
