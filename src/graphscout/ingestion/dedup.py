"""Corpus deduplication.

Two layers:
1. Exact dedup is free — paragraph ids are content hashes, so identical paragraphs
   already collapse to one id.
2. Near-duplicate dedup (MinHash + LSH) removes paragraphs that are trivial rewrites
   of each other, which would otherwise inflate retrieval recall (a query "finds"
   the evidence via a near-copy). Gold-supporting paragraphs are *protected* and
   never dropped, so recall against gold evidence stays exact.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from datasketch import MinHash, MinHashLSH

_TOKEN = re.compile(r"\w+")


def _shingles(text: str, k: int = 5) -> set[str]:
    """Word k-shingles for MinHash. Short texts fall back to their token set."""
    tokens = _TOKEN.findall(text.lower())
    if len(tokens) < k:
        return set(tokens)
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def _minhash(text: str, num_perm: int) -> MinHash:
    m = MinHash(num_perm=num_perm)
    for sh in _shingles(text):
        m.update(sh.encode())
    return m


class NearDuplicateFilter:
    """Streaming near-duplicate filter.

    Feed paragraphs in priority order (protected/gold first). `keep()` returns True
    the first time a paragraph is seen and False if it near-duplicates one already kept.
    Protected ids are always kept and still seed the index so later near-dups of them
    are dropped.
    """

    def __init__(self, threshold: float = 0.85, num_perm: int = 128) -> None:
        self._lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self._num_perm = num_perm
        self._seen: set[str] = set()
        self.near_dups_removed = 0

    def keep(self, pid: str, text: str, *, protected: bool = False) -> bool:
        if pid in self._seen:
            return False  # exact id already handled
        mh = _minhash(text, self._num_perm)
        if not protected and self._lsh.query(mh):
            self.near_dups_removed += 1
            return False
        self._seen.add(pid)
        self._lsh.insert(pid, mh)
        return True


def exact_dedup(items: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Collapse (pid, text) pairs by pid. Returns pid -> text."""
    out: dict[str, str] = {}
    for pid, text in items:
        out.setdefault(pid, text)
    return out
