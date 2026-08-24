"""LLM-as-judge: reference-based rubric scoring of answers (and pairwise arm comparison).

Grades what deterministic metrics can't — faithfulness (hallucination), completeness of the
reasoning chain, citation accuracy — against the gold answer and retrieved evidence.

Cost optimizations applied (per ADR-006):
- Batches API (50% off) for all scoring.
- Prompt caching of the rubric (stable system prefix, cached across every question).
- Terse structured output (four 1-5 ints + a short reason) — output tokens dominate cost.
- Disk cache keyed by content, so re-scoring an unchanged answer costs nothing.

The rubric hash is recorded on every score; changing the rubric invalidates calibration and
makes scores non-comparable across judge versions (guarded in calibration.py).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from graphscout.config import settings
from graphscout.llm.client import LLMClient, LLMRequest, LLMResult
from graphscout.observability.tracing import span
from graphscout.prompt_loader import load_prompt

DIMENSIONS = ("correctness", "faithfulness", "completeness", "citation_accuracy")

_SCORE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        **{d: {"type": "integer", "enum": [1, 2, 3, 4, 5]} for d in DIMENSIONS},
        "reason": {"type": "string"},
    },
    "required": [*DIMENSIONS, "reason"],
    "additionalProperties": False,
}

_PAIRWISE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["A", "B", "tie"]},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class JudgeItem:
    qid: str
    question: str
    gold_answer: str
    candidate_answer: str
    evidence: Sequence[tuple[str, str]]  # (pid, text) pairs shown to the judge


@dataclass(frozen=True)
class JudgeScore:
    correctness: int
    faithfulness: int
    completeness: int
    citation_accuracy: int
    reason: str
    judge_model: str
    rubric_hash: str


def _format_evidence(evidence: Sequence[tuple[str, str]]) -> str:
    if not evidence:
        return "(no evidence retrieved)"
    return "\n".join(f"[{pid}] {text}" for pid, text in evidence)


class Judge:
    def __init__(self, client: LLMClient, model: str | None = None) -> None:
        self._client = client
        self._model = model or settings.model_generation
        self._rubric, self.rubric_hash = load_prompt("judge_rubric.md")
        self._pairwise_prompt, self.pairwise_hash = load_prompt("judge_pairwise.md")

    # --- pointwise scoring ---------------------------------------------------------
    def _request(self, item: JudgeItem) -> LLMRequest:
        user = (
            f"QUESTION: {item.question}\n\n"
            f"GOLD ANSWER: {item.gold_answer}\n\n"
            f"CANDIDATE ANSWER: {item.candidate_answer}\n\n"
            f"EVIDENCE:\n{_format_evidence(item.evidence)}"
        )
        return LLMRequest(
            custom_id=item.qid,
            system=self._rubric,
            messages=[{"role": "user", "content": user}],
            model=self._model,
            max_tokens=200,  # four ints + a short reason
            output_schema=_SCORE_SCHEMA,
            schema_version=self.rubric_hash,  # rubric change => cache miss + new provenance
            cache_system=True,
        )

    def estimate_cost(self, items: Sequence[JudgeItem]) -> float:
        return self._client.estimate_requests_cost(
            [self._request(i) for i in items], batch=True, assumed_output_tokens=120
        )

    def score(self, items: Sequence[JudgeItem]) -> dict[str, JudgeScore]:
        with span("judge_score", n=len(items), model=self._model, rubric=self.rubric_hash):
            results = self._client.batch_complete([self._request(i) for i in items])
        scores: dict[str, JudgeScore] = {}
        skipped = 0
        for qid, res in results.items():
            data = _safe_json(res.text) if not res.refused else None
            if data is None:
                skipped += 1  # refused or truncated/malformed — skip the row, never the batch
                continue
            scores[qid] = JudgeScore(
                correctness=data["correctness"],
                faithfulness=data["faithfulness"],
                completeness=data["completeness"],
                citation_accuracy=data["citation_accuracy"],
                reason=data["reason"],
                judge_model=self._model,
                rubric_hash=self.rubric_hash,
            )
        if skipped:
            print(f"[judge] {skipped}/{len(items)} responses unusable (refused/malformed).")
        return scores

    # --- pairwise comparison (position-bias controlled) ----------------------------
    def _pairwise_request(
        self,
        qid: str,
        question: str,
        gold: str,
        evidence: Sequence[tuple[str, str]],
        answer_a: str,
        answer_b: str,
    ) -> LLMRequest:
        user = (
            f"QUESTION: {question}\n\n"
            f"GOLD ANSWER: {gold}\n\n"
            f"EVIDENCE:\n{_format_evidence(evidence)}\n\n"
            f"ANSWER A: {answer_a}\n\n"
            f"ANSWER B: {answer_b}"
        )
        return LLMRequest(
            custom_id=qid,
            system=self._pairwise_prompt,
            messages=[{"role": "user", "content": user}],
            model=self._model,
            max_tokens=120,
            output_schema=_PAIRWISE_SCHEMA,
            schema_version=self.pairwise_hash,
            cache_system=True,
        )

    def compare(
        self,
        items: Sequence[tuple[str, str, str, Sequence[tuple[str, str]], str, str]],
    ) -> dict[str, tuple[str, str]]:
        """Each item is (qid, question, gold, evidence, answer_a, answer_b). Returns
        {qid: (verdict_AB, verdict_BA)} — the second judged with A/B swapped, so
        calibration.position_bias can quantify order sensitivity."""
        forward = [self._pairwise_request(q, qs, g, e, a, b) for q, qs, g, e, a, b in items]
        swapped = [
            LLMRequest(
                **{**vars(self._pairwise_request(q, qs, g, e, b, a)), "custom_id": f"{q}::swap"}
            )
            for q, qs, g, e, a, b in items
        ]
        fwd = self._client.batch_complete(forward)
        rev = self._client.batch_complete(swapped)
        out: dict[str, tuple[str, str]] = {}
        for q, *_ in items:
            swap_id = f"{q}::swap"
            out[q] = (_verdict(fwd.get(q)), _verdict(rev.get(swap_id)))
        return out


def _safe_json(text: str) -> dict[str, Any] | None:
    """Parse a judge response defensively: truncated/malformed JSON (or a non-object) skips the
    row instead of killing the whole scoring batch — same convention as parse_answer/
    parse_extraction."""
    if not text.strip():
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _verdict(res: LLMResult | None) -> str:
    """A pairwise verdict, or 'tie' when the response is missing/refused/malformed — a neutral
    default that never counts toward either side."""
    if res is None or res.refused:
        return "tie"
    data = _safe_json(res.text)
    return str(data["verdict"]) if data and "verdict" in data else "tie"
