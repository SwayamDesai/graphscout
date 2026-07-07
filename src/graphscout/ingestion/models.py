"""Shared data models for ingestion.

A `paragraph_id` is content-derived (hash of normalized title+text), so the same
Wikipedia paragraph appearing under multiple MuSiQue questions maps to exactly one
corpus paragraph. This is what makes retrieval recall against gold evidence exact.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

_WS = re.compile(r"\s+")


def _normalize(text: str) -> str:
    return _WS.sub(" ", text).strip()


def paragraph_id(title: str, text: str) -> str:
    """Stable 16-hex-char content id for a paragraph."""
    payload = f"{_normalize(title)}\n{_normalize(text)}".encode()
    return hashlib.sha1(payload).hexdigest()[:16]


@dataclass(frozen=True)
class Paragraph:
    """One corpus paragraph, identified by content."""

    pid: str
    title: str
    text: str

    @classmethod
    def create(cls, title: str, text: str) -> Paragraph:
        title, text = _normalize(title), _normalize(text)
        return cls(pid=paragraph_id(title, text), title=title, text=text)


@dataclass(frozen=True)
class Hop:
    """One decomposition step of a multi-hop question."""

    question: str
    answer: str
    support_pid: str | None  # gold supporting paragraph for this hop, if resolvable


@dataclass(frozen=True)
class MuSiQueQuestion:
    """A MuSiQue record, normalized to content-addressed paragraphs."""

    qid: str
    question: str
    answer: str
    answer_aliases: tuple[str, ...]
    answerable: bool
    hop_count: int
    # Gold supporting paragraphs (content ids) for retrieval recall scoring.
    support_pids: tuple[str, ...]
    # All 20 paragraphs attached to this question (supporting + distractors).
    paragraphs: tuple[Paragraph, ...]
    decomposition: tuple[Hop, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit. Embedded on `embed_text` (with contextual prefix);
    the model is fed `parent_text` (small-to-big retrieval)."""

    chunk_id: str
    pid: str  # parent paragraph
    title: str
    section: str | None
    embed_text: str  # "{title} > {section}: {chunk}" — what gets embedded
    parent_text: str  # full parent paragraph — what the LLM sees
    ordinal: int  # position of this chunk within its paragraph
