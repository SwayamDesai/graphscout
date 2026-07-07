"""Load versioned prompt files and hash them.

Every run records the hash of each prompt it used; two runs are only comparable if their
prompt hashes match (the judge enforces this for its rubric). Prompts live in files, never
inline in code — so a prompt edit is a reviewable diff and a cache miss, not silent drift.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"


def load_prompt(name: str) -> tuple[str, str]:
    """Return (text, short_hash) for prompts/<name>."""
    text = (PROMPTS_DIR / name).read_text()
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    return text, digest
