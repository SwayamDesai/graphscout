"""LLM cache keying + pricing."""

from pathlib import Path

from graphscout.llm.cache import DiskCache
from graphscout.llm.pricing import estimate_cost


def test_cache_roundtrip(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path)
    key = DiskCache.key({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert cache.get(key) is None
    cache.put(key, {"text": "hello"})
    assert cache.get(key) == {"text": "hello"}


def test_key_is_order_independent() -> None:
    a = DiskCache.key({"model": "m", "system": "s"})
    b = DiskCache.key({"system": "s", "model": "m"})
    assert a == b


def test_key_changes_with_prompt() -> None:
    # A prompt edit must miss the cache, not serve a stale response.
    a = DiskCache.key({"messages": [{"role": "user", "content": "v1"}]})
    b = DiskCache.key({"messages": [{"role": "user", "content": "v2"}]})
    assert a != b


def test_batch_discount() -> None:
    # Sonnet 5 intro input rate is $2/MTok; batch halves it.
    full = estimate_cost("claude-sonnet-5", 1_000_000, 0)
    batched = estimate_cost("claude-sonnet-5", 1_000_000, 0, batch=True)
    assert full == 2.0
    assert batched == 1.0


def test_corrupt_entry_self_heals(tmp_path) -> None:  # type: ignore[no-untyped-def]
    # A truncated file (crash mid-write before puts were atomic) must read as a miss and be
    # removed — not poison the key with JSONDecodeError forever.
    cache = DiskCache(tmp_path)
    cache.put("k", {"a": 1})
    path = cache._path("k")
    path.write_text('{"a": 1, "trunc')  # simulate torn write
    assert cache.get("k") is None
    assert not path.exists()  # corrupt entry dropped
    cache.put("k", {"a": 2})  # key usable again
    assert cache.get("k") == {"a": 2}


def test_put_leaves_no_temp_files(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cache = DiskCache(tmp_path)
    cache.put("k", {"a": 1})
    leftovers = list(tmp_path.glob("*.tmp"))
    assert leftovers == []  # atomic replace consumed the temp file
