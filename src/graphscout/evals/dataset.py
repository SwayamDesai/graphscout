"""Load the questions for a named split from its committed manifest.

The manifest holds question ids (the frozen, auditable artifact); the full question
objects are reconstructed from MuSiQue at load time. Test-split ids are only ever loaded
by explicit request, never pulled into tuning paths (ADR-007 leakage rule).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from graphscout.ingestion import musique
from graphscout.ingestion.models import MuSiQueQuestion

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN_DIR = REPO_ROOT / "evals" / "golden"
GOLD_MAP_PATH = GOLDEN_DIR / "gold_chunks.json"
ARTICLE_MANIFEST_PATH = GOLDEN_DIR / "article_corpus_manifest.json"


def load_corpus_fingerprint() -> str:
    """Corpus identity for run provenance — so a corpus swap changes config_hash (M6)."""
    if not ARTICLE_MANIFEST_PATH.exists():
        return "unknown"
    m = json.loads(ARTICLE_MANIFEST_PATH.read_text())
    return str(m.get("chunk_fingerprint", "unknown"))


def load_split_ids(split: str) -> list[str]:
    manifest = json.loads((GOLDEN_DIR / f"{split}.json").read_text())
    return list(manifest["question_ids"])


def load_split_questions(
    split: str, dataset_id: str, source_split: str = "validation"
) -> list[MuSiQueQuestion]:
    wanted = set(load_split_ids(split))
    return [q for q in musique.load_split(dataset_id, source_split) if q.qid in wanted]


@dataclass(frozen=True)
class EvalQuestion:
    """A question paired with its full-article gold mapping. `gold_chunk_sets` has one
    covering-chunk-id set per gold paragraph — coverage recall scores against these."""

    qid: str
    question: str
    answer: str
    answer_aliases: tuple[str, ...]
    hop_count: int
    gold_chunk_sets: tuple[tuple[str, ...], ...]


def load_gold_map() -> dict[str, list[list[str]]]:
    data: dict[str, list[list[str]]] = json.loads(GOLD_MAP_PATH.read_text())
    return data


def load_eval_questions(
    split: str, dataset_id: str, source_split: str = "validation"
) -> list[EvalQuestion]:
    """Split questions joined with the committed gold_chunks.json mapping (full-article model)."""
    gold_map = load_gold_map()
    out: list[EvalQuestion] = []
    for q in load_split_questions(split, dataset_id, source_split):
        sets = gold_map.get(q.qid, [])
        out.append(
            EvalQuestion(
                qid=q.qid,
                question=q.question,
                answer=q.answer,
                answer_aliases=q.answer_aliases,
                hop_count=q.hop_count,
                gold_chunk_sets=tuple(tuple(s) for s in sets),
            )
        )
    return out
