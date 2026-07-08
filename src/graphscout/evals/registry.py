"""Versioned run records — the reproducibility ledger.

Each eval writes one JSON record capturing full provenance (git SHA, prompt hashes, config
hash, model ids, dataset/split) plus aggregate metrics (with CIs), per-question rows, and
measured cost. The recorded config/prompt/model provenance is what makes a run replayable
and what the CI gate (Phase 5) will diff against a stored baseline.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNS_DIR = REPO_ROOT / "evals" / "runs"


@dataclass
class RunRecord:
    run_id: str
    arm: str
    split: str
    k: int
    dataset_id: str
    n_questions: int
    git_sha: str
    config_hash: str
    prompt_hashes: dict[str, str]
    model_ids: dict[str, str]
    metrics: dict[str, list[float]]  # name -> [mean, lo, hi]
    cost_usd: float
    retrieval_only: bool
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    per_question: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)  # e.g. recall sweep, n_failed

    def write(self) -> Path:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        path = RUNS_DIR / f"{self.run_id}.json"
        path.write_text(json.dumps(asdict(self), indent=2))
        return path


def make_run_id(arm: str, split: str) -> str:
    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return f"{arm}_{split}_{ts}"
