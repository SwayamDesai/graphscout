"""Full-article corpus: gold->chunk mapping and title collection (no network)."""

from graphscout.ingestion.article_corpus import _covering_chunks, collect_titles
from graphscout.ingestion.chunking import chunk_document, word_token_counter
from graphscout.ingestion.models import MuSiQueQuestion, Paragraph


def test_chunk_document_splits_long_article() -> None:
    body = " ".join(f"word{i}" for i in range(400))
    art = Paragraph.create("Title", body)
    chunks = chunk_document(art, max_tokens=50, count=word_token_counter)
    assert len(chunks) > 1  # a real article splits into many chunks
    # parent_text is the chunk's own body (not the whole article) — long-doc small-to-big.
    assert all(word_token_counter(c.parent_text) <= 50 for c in chunks)
    assert all(c.embed_text.startswith("Title:") for c in chunks)


def test_covering_chunks_locates_gold_paragraph() -> None:
    body = (
        ("alpha beta gamma delta epsilon. " * 20)
        + "uniquegoldtoken zeta eta theta iota kappa. "
        + ("omega psi chi phi. " * 20)
    )
    art = Paragraph.create("T", body)
    chunks = chunk_document(art, max_tokens=15, count=word_token_counter)
    cover = _covering_chunks("uniquegoldtoken zeta eta theta iota kappa", chunks)
    assert cover
    by_id = {c.chunk_id: c for c in chunks}
    assert any("uniquegoldtoken" in by_id[cid].parent_text for cid in cover)


def test_covering_chunks_empty_inputs() -> None:
    some_chunk = chunk_document(Paragraph.create("t", "x y z"), max_tokens=50)
    assert _covering_chunks("anything", []) == []  # no chunks
    assert _covering_chunks("", some_chunk) == []  # empty gold text


def _q(qid: str, gold: Paragraph, distractor: Paragraph) -> MuSiQueQuestion:
    return MuSiQueQuestion(
        qid=qid,
        question="?",
        answer="a",
        answer_aliases=(),
        answerable=True,
        hop_count=2,
        support_pids=(gold.pid,),
        paragraphs=(gold, distractor),
    )


def test_collect_titles_splits_gold_and_distractors() -> None:
    gold = Paragraph.create("GoldArticle", "the gold supporting text")
    dist = Paragraph.create("DistractorArticle", "some other text")
    q = _q("q1", gold, dist)
    gold_titles, distractor_titles, gold_paras = collect_titles([q], [q])
    assert gold_titles == ["GoldArticle"]
    assert "DistractorArticle" in distractor_titles
    assert "GoldArticle" not in distractor_titles  # gold is never also a distractor
    assert gold_paras["q1"] == [("GoldArticle", "the gold supporting text")]
