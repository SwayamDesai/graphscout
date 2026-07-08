"""Deterministic metric behavior."""

from graphscout.evals.metrics import (
    all_support_at_k,
    bootstrap_ci,
    coverage_all_support_at_k,
    coverage_mrr,
    coverage_recall_at_k,
    exact_match,
    mrr,
    normalize_answer,
    recall_at_k,
    token_f1,
)


def test_normalize_strips_articles_punct_case() -> None:
    assert normalize_answer("The  Beatles!") == "beatles"
    assert normalize_answer("A New York") == "new york"


def test_exact_match_uses_aliases() -> None:
    assert exact_match("the USA", ["United States", "USA"]) == 1.0
    assert exact_match("France", ["Germany"]) == 0.0


def test_token_f1_partial_credit() -> None:
    assert token_f1("New York City", ["New York City"]) == 1.0
    f1 = token_f1("New York", ["New York City"])
    assert 0.0 < f1 < 1.0


def test_recall_at_k() -> None:
    retrieved = ["p1", "p2", "p3", "p4"]
    assert recall_at_k(retrieved, ["p1", "p3"], k=4) == 1.0
    assert recall_at_k(retrieved, ["p1", "p9"], k=4) == 0.5
    assert recall_at_k(retrieved, ["p3"], k=2) == 0.0  # p3 is rank 3, outside top-2


def test_all_support_and_mrr() -> None:
    retrieved = ["p9", "p1", "p2"]
    assert all_support_at_k(retrieved, ["p1", "p2"], k=3) == 1.0
    assert all_support_at_k(retrieved, ["p1", "p5"], k=3) == 0.0
    assert mrr(retrieved, ["p1"]) == 0.5  # first gold at rank 2
    assert mrr(retrieved, ["absent"]) == 0.0


def test_coverage_metrics() -> None:
    retrieved = ["c1", "c2", "c3", "c4"]
    # Two gold paragraphs: first covered by c2 OR c9, second by c4.
    gold = [["c2", "c9"], ["c4"]]
    assert coverage_recall_at_k(retrieved, gold, 4) == 1.0
    assert coverage_recall_at_k(retrieved, gold, 2) == 0.5  # only the first is in top-2
    assert coverage_all_support_at_k(retrieved, gold, 4) == 1.0
    assert coverage_all_support_at_k(retrieved, gold, 2) == 0.0
    assert coverage_mrr(retrieved, gold) == 0.5  # first covering chunk c2 at rank 2
    assert coverage_mrr(["x", "y"], gold) == 0.0
    assert coverage_recall_at_k(retrieved, [], 4) == 0.0


def test_bootstrap_ci_brackets_mean() -> None:
    values = [1.0] * 50 + [0.0] * 50
    mean, lo, hi = bootstrap_ci(values, n_samples=500, seed=1)
    assert abs(mean - 0.5) < 1e-9
    assert lo <= mean <= hi
    assert 0.0 <= lo < hi <= 1.0
