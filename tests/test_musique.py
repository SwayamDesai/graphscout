"""Normalization logic for MuSiQue records — pure, no network."""

from graphscout.ingestion.models import paragraph_id
from graphscout.ingestion.musique import normalize_record, parse_hop_count


def _raw() -> dict:
    return {
        "id": "2hop__460946_294723",
        "question": "Who is the spouse of the Green performer?",
        "answer": "Miquette Giraudy",
        "answer_aliases": [],
        "answerable": True,
        "paragraphs": [
            {
                "idx": 0,
                "title": "Grant's First Stand",
                "paragraph_text": "A jazz album.",
                "is_supporting": False,
            },
            {
                "idx": 10,
                "title": "Green (album)",
                "paragraph_text": "Performed by Steve Hillage.",
                "is_supporting": True,
            },
        ],
        "question_decomposition": [
            {
                "id": 460946,
                "question": "Green >> performer",
                "answer": "Steve Hillage",
                "paragraph_support_idx": 10,
            },
        ],
    }


def test_parse_hop_count() -> None:
    assert parse_hop_count("2hop__1_2") == 2
    assert parse_hop_count("4hop__1_2_3_4") == 4


def test_normalize_maps_support_to_content_id() -> None:
    q = normalize_record(_raw())
    assert q.hop_count == 2
    assert q.answerable is True
    # Support paragraph is content-addressed, matching the corpus id for the same text.
    expected = paragraph_id("Green (album)", "Performed by Steve Hillage.")
    assert q.support_pids == (expected,)
    assert q.decomposition[0].support_pid == expected


def test_paragraph_id_is_content_stable() -> None:
    # Whitespace differences normalize to the same id (dedup relies on this).
    a = paragraph_id("Title", "hello   world")
    b = paragraph_id("Title ", " hello world ")
    assert a == b
