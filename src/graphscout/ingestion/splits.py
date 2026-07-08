"""Stratified, seeded, leakage-safe eval splits.

Invariants (enforced and unit-tested):
- test is disjoint from dev_eval (nothing is ever tuned against test);
- ci_smoke and dev_slice are subsets of dev_eval (cheap iteration mirrors the dev set);
- splits are stratified by hop count and fully reproducible from (questions, seed).
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from graphscout.ingestion.models import MuSiQueQuestion


@dataclass(frozen=True)
class SplitSizes:
    test: int = 100
    dev_eval: int = 150
    ci_smoke: int = 30
    dev_slice: int = 10


def _stratified_sample(qids_by_hop: dict[int, list[str]], n: int, rng: random.Random) -> list[str]:
    """Proportional allocation across hop strata via the largest-remainder (Hamilton) method.

    Floor each stratum's exact quota, then hand the leftover seats to the largest fractional
    remainders (rng breaks ties), respecting each stratum's capacity. This sums to exactly n
    without the earlier end-truncation, which silently dropped the highest-hop stratum.
    Pools are pre-shuffled by the caller, so `pool[:alloc]` is a uniform random subset.
    """
    total = sum(len(v) for v in qids_by_hop.values())
    if n > total:
        raise ValueError(f"requested {n} questions but only {total} available")
    hops = sorted(qids_by_hop)
    exact = {h: n * len(qids_by_hop[h]) / total for h in hops}
    alloc = {h: int(exact[h]) for h in hops}  # floor

    order = list(hops)
    rng.shuffle(order)  # deterministic tie-break among equal remainders
    order.sort(key=lambda h: exact[h] - alloc[h], reverse=True)
    remaining = n - sum(alloc.values())
    i = 0
    while remaining > 0:
        h = order[i % len(order)]
        if alloc[h] < len(qids_by_hop[h]):
            alloc[h] += 1
            remaining -= 1
        i += 1
    return [q for h in hops for q in qids_by_hop[h][: alloc[h]]]


def _group_and_shuffle(
    qids: list[str], hop_of: dict[str, int], rng: random.Random
) -> dict[int, list[str]]:
    groups: dict[int, list[str]] = defaultdict(list)
    for q in qids:
        groups[hop_of[q]].append(q)
    for pool in groups.values():
        rng.shuffle(pool)
    return dict(groups)


def build_splits(
    questions: list[MuSiQueQuestion], sizes: SplitSizes, seed: int
) -> dict[str, list[str]]:
    """Return {split_name: [qid, ...]} honoring the disjointness/subset invariants."""
    rng = random.Random(seed)
    hop_of = {q.qid: q.hop_count for q in questions}
    all_ids = sorted(hop_of)  # sorted for determinism before shuffling

    grouped = _group_and_shuffle(all_ids, hop_of, rng)
    test = _stratified_sample(grouped, sizes.test, rng)

    remaining = _group_and_shuffle([q for q in all_ids if q not in set(test)], hop_of, rng)
    dev_eval = _stratified_sample(remaining, sizes.dev_eval, rng)

    dev_grouped = _group_and_shuffle(dev_eval, hop_of, rng)
    ci_smoke = _stratified_sample(dev_grouped, sizes.ci_smoke, rng)
    dev_slice = _stratified_sample(_group_and_shuffle(ci_smoke, hop_of, rng), sizes.dev_slice, rng)

    return {
        "test": sorted(test),
        "dev_eval": sorted(dev_eval),
        "ci_smoke": sorted(ci_smoke),
        "dev_slice": sorted(dev_slice),
    }


def assert_invariants(splits: dict[str, list[str]]) -> None:
    test, dev_eval = set(splits["test"]), set(splits["dev_eval"])
    ci_smoke, dev_slice = set(splits["ci_smoke"]), set(splits["dev_slice"])
    if test & dev_eval:
        raise AssertionError("leakage: test overlaps dev_eval")
    if not ci_smoke <= dev_eval:
        raise AssertionError("ci_smoke must be a subset of dev_eval")
    if not dev_slice <= ci_smoke:
        raise AssertionError("dev_slice must be a subset of ci_smoke")


def write_manifests(
    splits: dict[str, list[str]], questions: list[MuSiQueQuestion], out_dir: Path, seed: int
) -> None:
    """Write one committable JSON manifest per split (ids + hop metadata for auditability)."""
    hop_of = {q.qid: q.hop_count for q in questions}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, qids in splits.items():
        strata: dict[int, int] = defaultdict(int)
        for q in qids:
            strata[hop_of[q]] += 1
        manifest = {
            "split": name,
            "seed": seed,
            "count": len(qids),
            "hop_distribution": dict(sorted(strata.items())),
            "frozen": name == "test",
            "question_ids": qids,
        }
        (out_dir / f"{name}.json").write_text(json.dumps(manifest, indent=2))
