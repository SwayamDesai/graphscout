"""Fetch full plaintext Wikipedia articles via the MediaWiki API, disk-cached.

Production RAG runs over long documents, not pre-chunked paragraphs. Rebuilding the corpus
from full articles makes the chunking pipeline genuinely active (an article splits into many
chunks) while keeping MuSiQue's gold-labeled multi-hop questions.

Caching: each article is cached to disk keyed by normalized title, so the ~4k-article fetch
is paid once and every rebuild afterwards is free and offline. Rate-limited + retried to be
a polite API citizen.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

_API = "https://en.wikipedia.org/w/api.php"
_UA = "GraphScout-research/0.1 (educational RAG project; desaiswayam71@gmail.com)"


def _cache_name(title: str) -> str:
    return hashlib.sha1(title.strip().lower().encode()).hexdigest()[:20] + ".json"


class WikipediaClient:
    def __init__(self, cache_dir: str | Path, delay: float = 0.1, max_retries: int = 4) -> None:
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.delay = delay
        self.max_retries = max_retries

    def fetch(self, title: str) -> str | None:
        """Return the full plaintext of `title` (following redirects), or None if it doesn't
        resolve. Result (including a null for misses) is cached so we never refetch."""
        path = self.cache / _cache_name(title)
        if path.exists():
            cached: dict[str, str | None] = json.loads(path.read_text())
            return cached.get("extract")

        extract = self._request(title)
        path.write_text(json.dumps({"title": title, "extract": extract}, ensure_ascii=False))
        return extract

    def _request(self, title: str) -> str | None:
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "format": "json",
                "prop": "extracts",
                "explaintext": 1,
                "redirects": 1,
                "titles": title,
            }
        )
        req = urllib.request.Request(f"{_API}?{params}", headers={"User-Agent": _UA})
        for attempt in range(self.max_retries):
            try:
                time.sleep(self.delay)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.load(resp)
                page = next(iter(data["query"]["pages"].values()))
                if "missing" in page:
                    return None
                extract = page.get("extract")
                return extract if extract else None
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
                if attempt == self.max_retries - 1:
                    return None
                time.sleep(2**attempt)  # exponential backoff on transient failures
        return None
