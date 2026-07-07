"""Split construction — leakage invariants, determinism, stratification."""

from graphscout.ingestion.models import MuSiQueQuestion
from graphscout.ingestion.splits import (
    SplitSizes,
    assert_invariants,
    build_splits,
)


def _questions(n_per_hop: int = 120) -> list[MuSiQueQuestion]:
    qs: list[MuSiQueQuestion] = []
    for hop in (2, 3, 4):
        for i in range(n_per_hop):
            qs.append(
                MuSiQueQuestion(
                    qid=f"{hop}hop__{hop}_{i}",
                    question="q",
                    answer="a",
                    answer_aliases=(),
                    answerable=True,
                    hop_count=hop,
                    support_pids=(),
                    paragraphs=(),
                )
            )
    return qs


SIZES = SplitSizes(test=60, dev_eval=90, ci_smoke=30, dev_slice=10)


def test_invariants_hold() -> None:
    splits = build_splits(_questions(), SIZES, seed=42)
    assert_invariants(splits)  # raises on any leakage/subset violation


def test_exact_counts() -> None:
    splits = build_splits(_questions(), SIZES, seed=42)
    assert len(splits["test"]) == 60
    assert len(splits["dev_eval"]) == 90
    assert len(splits["ci_smoke"]) == 30
    assert len(splits["dev_slice"]) == 10


def test_determinism() -> None:
    a = build_splits(_questions(), SIZES, seed=42)
    b = build_splits(_questions(), SIZES, seed=42)
    assert a == b


def test_different_seed_changes_selection() -> None:
    a = build_splits(_questions(), SIZES, seed=1)
    b = build_splits(_questions(), SIZES, seed=2)
    assert a["test"] != b["test"]


def test_stratification_covers_all_hops() -> None:
    splits = build_splits(_questions(), SIZES, seed=42)
    hop_of = {q.qid: q.hop_count for q in _questions()}
    hops_in_dev = {hop_of[q] for q in splits["dev_eval"]}
    assert hops_in_dev == {2, 3, 4}
