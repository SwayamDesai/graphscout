"""Fetch full plaintext Wikipedia articles via the MediaWiki API, disk-cached.

Production RAG runs over long documents, not pre-chunked paragraphs. Rebuilding the corpus
from full articles makes the chunking pipeline genuinely active (an article splits into many
chunks) while keeping MuSiQue's gold-labeled multi-hop questions.

Caching correctness is critical: the ~4k-article fetch is paid once and every rebuild after
is offline from cache. So a *transient* failure (timeout, 429, 5xx, truncated body) must NOT
be cached as a permanent "missing" — only a definitive missing/ok outcome is written. Otherwise
one network blip during the big fetch would silently, permanently cap recall on a gold article.
The API's *resolved* title (post-redirect/normalization) is returned so callers can dedup.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

_API = "https://en.wikipedia.org/w/api.php"
_UA = "GraphScout-research/0.1 (educational RAG project; desaiswayam71@gmail.com)"


@dataclass(frozen=True)
class FetchResult:
    status: str  # "ok" | "missing" | "error"
    resolved_title: str | None  # post-redirect/normalization title (None unless ok)
    extract: str | None  # full plaintext (None unless ok)


def _cache_name(title: str) -> str:
    return hashlib.sha1(title.strip().lower().encode()).hexdigest()[:20] + ".json"


class WikipediaClient:
    def __init__(self, cache_dir: str | Path, delay: float = 0.1, max_retries: int = 4) -> None:
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.delay = delay
        self.max_retries = max_retries

    def fetch(self, title: str) -> FetchResult:
        """Return the full plaintext of `title` (following redirects). Definitive outcomes
        (ok/missing) are cached; transient errors are NOT cached, so the next run refetches."""
        path = self.cache / _cache_name(title)
        if path.exists():
            d = json.loads(path.read_text())
            if "status" in d:
                return FetchResult(d["status"], d.get("resolved_title"), d.get("extract"))
            # Legacy cache (pre-status probe format {title, extract}): trust a present
            # extract; a legacy null may have been a transient failure, so refetch it.
            legacy = d.get("extract")
            if legacy:
                return FetchResult("ok", d.get("resolved_title") or d.get("title") or title, legacy)

        result = self._request(title)
        if result.status != "error":  # never cache a transient failure as a permanent miss
            path.write_text(
                json.dumps(
                    {
                        "status": result.status,
                        "resolved_title": result.resolved_title,
                        "extract": result.extract,
                    },
                    ensure_ascii=False,
                )
            )
        return result

    def _request(self, title: str) -> FetchResult:
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "format": "json",
                "prop": "extracts|pageprops",
                "explaintext": 1,
                "redirects": 1,
                "maxlag": 5,  # MediaWiki bot courtesy: back off when the API is lagging
                "titles": title,
            }
        )
        req = urllib.request.Request(f"{_API}?{params}", headers={"User-Agent": _UA})
        for attempt in range(self.max_retries):
            try:
                time.sleep(self.delay)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.load(resp)
            except urllib.error.HTTPError as e:
                if e.code in (429, 503) and attempt < self.max_retries - 1:
                    retry_after = e.headers.get("Retry-After") if e.headers else None
                    time.sleep(
                        int(retry_after) if retry_after and retry_after.isdigit() else 2**attempt
                    )
                    continue
                if attempt < self.max_retries - 1:
                    time.sleep(2**attempt)
                    continue
                return FetchResult("error", None, None)
            except (urllib.error.URLError, TimeoutError, ValueError):
                if attempt < self.max_retries - 1:
                    time.sleep(2**attempt)
                    continue
                return FetchResult("error", None, None)

            # Defensive parse: a maxlag/error response or truncated body lacks query.pages.
            pages = data.get("query", {}).get("pages")
            if not pages:
                if attempt < self.max_retries - 1:
                    time.sleep(2**attempt)
                    continue
                return FetchResult("error", None, None)

            page = next(iter(pages.values()))
            if "missing" in page or page.get("pageprops", {}).get("disambiguation") is not None:
                return FetchResult("missing", None, None)  # missing or disambiguation page
            extract = page.get("extract")
            if not extract:
                return FetchResult("missing", None, None)
            return FetchResult("ok", page.get("title", title), extract)
        return FetchResult("error", None, None)
