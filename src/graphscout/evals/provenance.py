"""Run provenance: the metadata that makes an eval number reproducible and comparable.

Every run records the git SHA, the content hash of each prompt used, a hash of the run
config, the model ids, and the dataset/split version. Two runs are comparable only if these
line up — the harness stores them so "arm 3 beat arm 1 by 14 points" is a claim you can
re-derive, not an anecdote (this is also what the judge-prompt-hash guard checks).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def prompt_hash(relative_path: str) -> str:
    return hash_text((REPO_ROOT / relative_path).read_text())


def config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
