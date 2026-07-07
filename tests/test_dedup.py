"""Dedup — exact id collapse, near-duplicate removal, and gold protection."""

from graphscout.ingestion.dedup import NearDuplicateFilter, exact_dedup


def test_exact_dedup_collapses_by_id() -> None:
    out = exact_dedup([("a", "x"), ("a", "x2"), ("b", "y")])
    assert out == {"a": "x", "b": "y"}  # first write wins


def test_near_duplicate_is_dropped() -> None:
    f = NearDuplicateFilter(threshold=0.6)
    base = "The quick brown fox jumps over the lazy dog near the river bank today."
    near = "The quick brown fox jumps over the lazy dog near the river bank now."
    assert f.keep("p1", base) is True
    assert f.keep("p2", near) is False
    assert f.near_dups_removed == 1


def test_protected_paragraph_is_never_dropped() -> None:
    f = NearDuplicateFilter(threshold=0.6)
    base = "The quick brown fox jumps over the lazy dog near the river bank today."
    near = "The quick brown fox jumps over the lazy dog near the river bank now."
    assert f.keep("gold1", base, protected=True) is True
    # An identical-content protected paragraph must survive even as a near-dup.
    assert f.keep("gold2", near, protected=True) is True
    assert f.near_dups_removed == 0


def test_same_id_seen_twice_returns_false() -> None:
    f = NearDuplicateFilter()
    assert f.keep("p", "some text here") is True
    assert f.keep("p", "some text here") is False
