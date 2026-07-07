"""Load and normalize MuSiQue records into content-addressed models.

Kept free of the heavy `datasets` import at module top so unit tests can exercise
the pure normalization logic (`normalize_record`) without a network dependency.
"""

from __future__ import annotations

from typing import Any

from graphscout.ingestion.models import Hop, MuSiQueQuestion, Paragraph, paragraph_id


def parse_hop_count(qid: str) -> int:
    """MuSiQue ids look like '2hop__460946_294723' -> 2."""
    head = qid.split("hop", 1)[0]
    return int(head)


def normalize_record(rec: dict[str, Any]) -> MuSiQueQuestion:
    """Convert a raw MuSiQue dataset row into a MuSiQueQuestion.

    Supporting paragraphs are identified by content id so they line up with the
    deduplicated corpus regardless of which question they were attached to.
    """
    raw_paras = rec["paragraphs"]
    paragraphs = tuple(Paragraph.create(p["title"], p["paragraph_text"]) for p in raw_paras)
    # idx (position within this question's list) -> content id
    idx_to_pid = {p["idx"]: para.pid for p, para in zip(raw_paras, paragraphs, strict=True)}

    support_pids = tuple(idx_to_pid[p["idx"]] for p in raw_paras if p.get("is_supporting", False))

    decomposition = tuple(
        Hop(
            question=step["question"],
            answer=step["answer"],
            support_pid=_resolve_support(step, raw_paras, paragraphs),
        )
        for step in rec.get("question_decomposition", [])
    )

    return MuSiQueQuestion(
        qid=rec["id"],
        question=rec["question"],
        answer=rec["answer"],
        answer_aliases=tuple(rec.get("answer_aliases", []) or []),
        answerable=bool(rec["answerable"]),
        hop_count=parse_hop_count(rec["id"]),
        support_pids=support_pids,
        paragraphs=paragraphs,
        decomposition=decomposition,
    )


def _resolve_support(
    step: dict[str, Any], raw_paras: list[dict[str, Any]], paragraphs: tuple[Paragraph, ...]
) -> str | None:
    idx = step.get("paragraph_support_idx")
    if idx is None:
        return None
    for p, para in zip(raw_paras, paragraphs, strict=True):
        if p["idx"] == idx:
            return para.pid
    return None


def load_split(dataset_id: str, split: str) -> list[MuSiQueQuestion]:
    """Load and normalize a full MuSiQue split. Imports `datasets` lazily."""
    from datasets import load_dataset

    ds = load_dataset(dataset_id, split=split)
    return [normalize_record(rec) for rec in ds]


def unique_paragraphs(questions: list[MuSiQueQuestion]) -> dict[str, Paragraph]:
    """Collapse all paragraphs across questions to a content-id -> Paragraph map."""
    out: dict[str, Paragraph] = {}
    for q in questions:
        for para in q.paragraphs:
            out.setdefault(para.pid, para)
    return out


__all__ = [
    "load_split",
    "normalize_record",
    "paragraph_id",
    "parse_hop_count",
    "unique_paragraphs",
]
