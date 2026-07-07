"""Chunking behavior — contextual prefix, size discipline, small-to-big parent."""

from graphscout.ingestion.chunking import chunk_paragraph, word_token_counter
from graphscout.ingestion.models import Paragraph


def test_short_paragraph_is_one_chunk_with_prefix() -> None:
    para = Paragraph.create("Grant Green", "A jazz guitarist.")
    chunks = chunk_paragraph(para, max_tokens=400)
    assert len(chunks) == 1
    assert chunks[0].embed_text == "Grant Green: A jazz guitarist."
    assert chunks[0].parent_text == "A jazz guitarist."  # small-to-big: full paragraph


def test_oversized_paragraph_splits_within_budget() -> None:
    text = " ".join(f"Sentence number {i} here." for i in range(60))
    para = Paragraph.create("Title", text)
    chunks = chunk_paragraph(para, max_tokens=20, count=word_token_counter)
    assert len(chunks) > 1
    # No chunk body (excluding the prefix) exceeds the token budget.
    for c in chunks:
        body = c.embed_text.split(": ", 1)[1]
        assert word_token_counter(body) <= 20
    # Every chunk keeps the full parent paragraph for the LLM.
    assert all(c.parent_text == para.text for c in chunks)
    # Ordinals are contiguous.
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_section_prefix_when_present() -> None:
    para = Paragraph.create("Album", "Track listing.")
    chunks = chunk_paragraph(para, max_tokens=400, section="Reception")
    assert chunks[0].embed_text.startswith("Album > Reception: ")
