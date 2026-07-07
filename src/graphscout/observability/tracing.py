"""Langfuse tracing — a thin, always-safe wrapper.

Design: observability must never be load-bearing for correctness. If Langfuse keys are
unset (local dev, CI), every span is a no-op and the pipeline runs unchanged. When keys
are present (self-hosted Langfuse via docker-compose.langfuse.yml, or the cloud free tier),
the same calls emit nested spans with token/cost metadata.

Usage:
    with span("retrieve", query=q) as s:
        chunks = retriever.retrieve(q, k)
        s.update(output={"k": len(chunks)})
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from typing import Any, Protocol


class Span(Protocol):
    def update(self, **kwargs: Any) -> None: ...


class _NoopSpan:
    def update(self, **kwargs: Any) -> None:
        return None


def _enabled() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


@contextlib.contextmanager
def span(name: str, **inputs: Any) -> Iterator[Span]:
    """Open a trace span. No-op unless Langfuse is configured."""
    if not _enabled():
        yield _NoopSpan()
        return

    from langfuse import Langfuse

    client = Langfuse()
    observation = client.span(name=name, input=inputs or None)
    try:
        yield observation
    finally:
        observation.end()
        client.flush()
