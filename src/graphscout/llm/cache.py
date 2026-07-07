"""Content-addressed disk cache for LLM calls.

Cache key = sha256 over (model, system, messages, output_schema, schema_version). Because
prompt text and schema are part of the key, editing a prompt or schema *misses* the cache
rather than serving a stale response (ADR-006 cache-poisoning mitigation). Nothing is ever
paid for twice within or across runs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class DiskCache:
    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(payload: dict[str, Any]) -> str:
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
        return hashlib.sha256(blob).hexdigest()

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text())  # type: ignore[no-any-return]

    def put(self, key: str, value: dict[str, Any]) -> None:
        self._path(key).write_text(json.dumps(value, ensure_ascii=False))
