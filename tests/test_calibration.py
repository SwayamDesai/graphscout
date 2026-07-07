"""Calibration statistics: weighted kappa, gold agreement, position bias."""

from graphscout.evals.calibration import (
    agreement_with_gold,
    position_bias,
    weighted_cohen_kappa,
)


def test_kappa_perfect_agreement() -> None:
    a = [1, 2, 3, 4, 5, 3, 2]
    assert weighted_cohen_kappa(a, a) == 1.0


def test_kappa_near_agreement_beats_disagreement() -> None:
    gold = [5, 4, 3, 2, 1, 5, 4, 3, 2, 1]
    close = [5, 5, 3, 2, 1, 4, 4, 3, 2, 1]  # off by 1 twice
    far = [1, 1, 3, 5, 5, 1, 4, 3, 2, 1]  # several large flips
    assert weighted_cohen_kappa(gold, close) > weighted_cohen_kappa(gold, far)


def test_kappa_quadratic_penalizes_large_gaps() -> None:
    # A 5-vs-1 disagreement should hurt more than 5-vs-4.
    small = weighted_cohen_kappa([5, 1, 3], [4, 1, 3])
    large = weighted_cohen_kappa([5, 1, 3], [1, 1, 3])
    assert small > large


def test_agreement_with_gold() -> None:
    judge = [5, 4, 1, 2, 5]
    gold = [True, True, False, False, True]
    assert agreement_with_gold(judge, gold, threshold=4)["accuracy"] == 1.0
    # Lowering nothing but flipping one gold label drops agreement.
    assert agreement_with_gold(judge, [True, True, False, True, True])["accuracy"] == 0.8


def test_position_bias_consistent_judge() -> None:
    # Forward 'A' -> swapped should say 'B' for a consistent judge.
    pairs = [("A", "B"), ("B", "A"), ("tie", "tie")]
    stats = position_bias(pairs)
    assert stats["consistency"] == 1.0
    assert stats["bias_rate"] == 0.0


def test_position_bias_first_slot_lover() -> None:
    # Always picks whatever is listed first -> maximally biased.
    pairs = [("A", "A"), ("A", "A")]
    stats = position_bias(pairs)
    assert stats["bias_rate"] == 1.0
    assert stats["first_slot_preference"] == 1.0
