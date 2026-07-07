"""Load the questions for a named split from its committed manifest.

The manifest holds question ids (the frozen, auditable artifact); the full question
objects are reconstructed from MuSiQue at load time. Test-split ids are only ever loaded
by explicit request, never pulled into tuning paths (ADR-007 leakage rule).
"""

from __future__ import annotations

import json
from pathlib import Path

from graphscout.ingestion import musique
from graphscout.ingestion.models import MuSiQueQuestion

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN_DIR = REPO_ROOT / "evals" / "golden"


def load_split_ids(split: str) -> list[str]:
    manifest = json.loads((GOLDEN_DIR / f"{split}.json").read_text())
    return list(manifest["question_ids"])


def load_split_questions(
    split: str, dataset_id: str, source_split: str = "validation"
) -> list[MuSiQueQuestion]:
    wanted = set(load_split_ids(split))
    return [q for q in musique.load_split(dataset_id, source_split) if q.qid in wanted]
