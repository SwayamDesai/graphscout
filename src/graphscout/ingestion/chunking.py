"""Paragraph-aligned chunking with contextual prefix and small-to-big retrieval (ADR-005).

- Respect paragraph boundaries; only split paragraphs above `max_tokens`, recursively
  on sentence then whitespace boundaries.
- Prefix every chunk with "{title} > {section}: " (or "{title}: ") before embedding, so
  a chunk carries its referent and dangling pronouns resolve.
- Embed the (small) chunk but keep the parent paragraph text for the LLM (small-to-big).

The token counter is injected so chunking is unit-testable without a tokenizer, and the
real pipeline can pass the embedding model's own tokenizer for exact size decisions.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from graphscout.ingestion.models import Chunk, Paragraph

TokenCounter = Callable[[str], int]

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"\S+")


def word_token_counter(text: str) -> int:
    """Cheap deterministic counter for tests and as a safe default."""
    return len(_WORD.findall(text))


def _context_prefix(title: str, section: str | None) -> str:
    return f"{title} > {section}: " if section else f"{title}: "


def _split_oversized(text: str, max_tokens: int, count: TokenCounter) -> list[str]:
    """Greedily pack sentences into <= max_tokens pieces; hard-split any lone sentence
    that is itself oversized, so no piece ever exceeds the budget."""
    pieces: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            pieces.append(" ".join(buf))
            buf.clear()

    for sentence in _SENTENCE.split(text):
        if not sentence:
            continue
        if count(sentence) > max_tokens:
            flush()
            pieces.extend(_hard_split(sentence, max_tokens, count))
            continue
        candidate = " ".join([*buf, sentence])
        if buf and count(candidate) > max_tokens:
            flush()
        buf.append(sentence)
    flush()
    return pieces


def _hard_split(text: str, max_tokens: int, count: TokenCounter) -> list[str]:
    words = _WORD.findall(text)
    pieces, buf = [], []
    for w in words:
        buf.append(w)
        if count(" ".join(buf)) > max_tokens:
            buf.pop()
            if buf:
                pieces.append(" ".join(buf))
            buf = [w]
    if buf:
        pieces.append(" ".join(buf))
    return pieces


def chunk_paragraph(
    para: Paragraph,
    max_tokens: int,
    count: TokenCounter = word_token_counter,
    section: str | None = None,
) -> list[Chunk]:
    prefix = _context_prefix(para.title, section)
    bodies = (
        [para.text]
        if count(para.text) <= max_tokens
        else _split_oversized(para.text, max_tokens, count)
    )
    return [
        Chunk(
            chunk_id=f"{para.pid}:{i}",
            pid=para.pid,
            title=para.title,
            section=section,
            embed_text=f"{prefix}{body}",
            parent_text=para.text,
            ordinal=i,
        )
        for i, body in enumerate(bodies)
    ]


def chunk_corpus(
    paragraphs: list[Paragraph], max_tokens: int, count: TokenCounter = word_token_counter
) -> list[Chunk]:
    out: list[Chunk] = []
    for para in paragraphs:
        out.extend(chunk_paragraph(para, max_tokens, count))
    return out
