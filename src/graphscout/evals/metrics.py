"""Deterministic evaluation metrics.

Retrieval — chunk-level coverage (full-article corpus; the live scoring path):
  - coverage_recall@k / coverage_all_support@k / coverage_mrr, scored against one
    covering-chunk-id set per gold paragraph (a gold paragraph is retrieved iff any of its
    covering chunks is in the top-k).
The plain recall@k / all_support@k / mrr below are the paragraph-level equivalents, kept as
reference implementations (the coverage_* functions generalize them to id-sets).

Answer (SQuAD/MuSiQue normalization):
  - exact_match, token_f1, both maxed over the gold answer + its aliases

Plus a bootstrap CI so headline numbers are reported as "61.2 [58.4, 63.9]", not bare points.
"""

from __future__ import annotations

import random
import re
import string
from collections.abc import Sequence

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    text = text.lower().translate(_PUNCT)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(pred: str, golds: Sequence[str]) -> float:
    npred = normalize_answer(pred)
    return float(any(npred == normalize_answer(g) for g in golds))


def token_f1(pred: str, golds: Sequence[str]) -> float:
    return max((_f1_single(pred, g) for g in golds), default=0.0)


def _f1_single(pred: str, gold: str) -> float:
    pt, gt = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common: dict[str, int] = {}
    for tok in pt:
        if tok in gt:
            common[tok] = common.get(tok, 0) + 1
    n_same = sum(min(c, gt.count(t)) for t, c in common.items())
    if n_same == 0:
        return 0.0
    precision, recall = n_same / len(pt), n_same / len(gt)
    return 2 * precision * recall / (precision + recall)


def recall_at_k(retrieved_pids: Sequence[str], gold_pids: Sequence[str], k: int) -> float:
    if not gold_pids:
        return 0.0
    topk = set(retrieved_pids[:k])
    hit = sum(1 for g in set(gold_pids) if g in topk)
    return hit / len(set(gold_pids))


def all_support_at_k(retrieved_pids: Sequence[str], gold_pids: Sequence[str], k: int) -> float:
    if not gold_pids:
        return 0.0
    topk = set(retrieved_pids[:k])
    return float(all(g in topk for g in set(gold_pids)))


def mrr(retrieved_pids: Sequence[str], gold_pids: Sequence[str]) -> float:
    gold = set(gold_pids)
    for rank, pid in enumerate(retrieved_pids, start=1):
        if pid in gold:
            return 1.0 / rank
    return 0.0


# --- Coverage metrics (full-article corpus) ------------------------------------------
# A gold paragraph maps to the chunk(s) that cover it; it is "retrieved" iff any covering
# chunk is in the top-k. `gold_sets` is one covering-chunk-id set per gold paragraph.


def coverage_recall_at_k(
    retrieved_chunk_ids: Sequence[str], gold_sets: Sequence[Sequence[str]], k: int
) -> float:
    if not gold_sets:
        return 0.0
    topk = set(retrieved_chunk_ids[:k])
    covered = sum(1 for s in gold_sets if topk.intersection(s))
    return covered / len(gold_sets)


def coverage_all_support_at_k(
    retrieved_chunk_ids: Sequence[str], gold_sets: Sequence[Sequence[str]], k: int
) -> float:
    if not gold_sets:
        return 0.0
    topk = set(retrieved_chunk_ids[:k])
    return float(all(topk.intersection(s) for s in gold_sets))


def coverage_mrr(retrieved_chunk_ids: Sequence[str], gold_sets: Sequence[Sequence[str]]) -> float:
    gold_flat: set[str] = set().union(*(set(s) for s in gold_sets)) if gold_sets else set()
    for rank, cid in enumerate(retrieved_chunk_ids, start=1):
        if cid in gold_flat:
            return 1.0 / rank
    return 0.0


def bootstrap_ci(
    values: Sequence[float], *, n_samples: int = 1000, confidence: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """Return (mean, lo, hi) where [lo, hi] is the bootstrap percentile CI of the mean."""
    if not values:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_samples))
    lo_idx = int((1 - confidence) / 2 * n_samples)
    hi_idx = int((1 + confidence) / 2 * n_samples) - 1
    mean = sum(values) / n
    return mean, means[lo_idx], means[hi_idx]
