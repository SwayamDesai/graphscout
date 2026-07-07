"""Build the ~60k-paragraph corpus (ADR-004, ADR-007).

Order matters: gold-supporting paragraphs from the eval questions go in first and are
*protected* (never dropped as near-duplicates), guaranteeing every question's evidence is
retrievable. A seeded random stream of paragraphs from other questions then tops the corpus
up to `target` unique paragraphs, dropping near-duplicates as it goes.

The manifest is a small, committable fingerprint (recipe + counts + a content hash of the
sorted paragraph ids), not the 60k-id list — the corpus is reproducible from the recipe,
and the hash lets `make reproduce` verify a rebuild is byte-identical.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from datetime import UTC, datetime

from graphscout.ingestion.dedup import NearDuplicateFilter
from graphscout.ingestion.models import MuSiQueQuestion, Paragraph


@dataclass(frozen=True)
class CorpusResult:
    paragraphs: list[Paragraph]
    manifest: dict[str, object]


def _fingerprint(pids: list[str]) -> str:
    joined = "\n".join(sorted(pids)).encode()
    return hashlib.sha256(joined).hexdigest()


def build_corpus(
    eval_questions: list[MuSiQueQuestion],
    distractor_questions: list[MuSiQueQuestion],
    *,
    target: int,
    seed: int,
    dataset_id: str,
    threshold: float = 0.85,
) -> CorpusResult:
    filt = NearDuplicateFilter(threshold=threshold)
    kept: dict[str, Paragraph] = {}

    # Pass 1: protected gold/eval paragraphs — always kept.
    for q in eval_questions:
        for para in q.paragraphs:
            if filt.keep(para.pid, para.text, protected=True):
                kept[para.pid] = para
    n_protected = len(kept)

    # Pass 2: seeded distractor stream until we hit target unique paragraphs.
    stream: list[Paragraph] = [p for q in distractor_questions for p in q.paragraphs]
    random.Random(seed).shuffle(stream)
    for para in stream:
        if len(kept) >= target:
            break
        if filt.keep(para.pid, para.text, protected=False):
            kept[para.pid] = para

    paragraphs = list(kept.values())
    manifest: dict[str, object] = {
        "dataset_id": dataset_id,
        "seed": seed,
        "target_paragraphs": target,
        "minhash_threshold": threshold,
        "n_eval_questions": len(eval_questions),
        "n_protected_paragraphs": n_protected,
        "n_paragraphs": len(paragraphs),
        "n_near_dups_removed": filt.near_dups_removed,
        "paragraph_id_sha256": _fingerprint([p.pid for p in paragraphs]),
        "created_at": datetime.now(UTC).isoformat(),
    }
    return CorpusResult(paragraphs=paragraphs, manifest=manifest)
