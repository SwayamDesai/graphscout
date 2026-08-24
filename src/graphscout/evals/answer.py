"""Single-shot answer generation for arms 1 & 2.

Formats retrieved paragraphs into an id-tagged context block, asks Claude for a
schema-constrained answer (answer + cited paragraph ids + a sufficiency flag), and parses
it. The sufficiency flag is the grounding signal: the model declares when the retrieved
context can't support an answer instead of fabricating one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graphscout.llm.client import LLMRequest
from graphscout.retrieval.base import ScoredChunk

REPO_ROOT = Path(__file__).resolve().parents[3]

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "cited_chunk_ids": {"type": "array", "items": {"type": "string"}},
        "sufficient": {"type": "boolean"},
    },
    "required": ["answer", "cited_chunk_ids", "sufficient"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class AnswerOutput:
    answer: str
    cited_chunk_ids: list[str]
    sufficient: bool


def load_answer_system() -> str:
    return (REPO_ROOT / "prompts" / "answer_baseline.md").read_text()


def format_context(chunks: list[ScoredChunk]) -> str:
    return "\n\n".join(f"[{c.chunk_id}] {c.title}: {c.text}" for c in chunks)


def build_answer_request(
    custom_id: str,
    question: str,
    chunks: list[ScoredChunk],
    *,
    model: str,
    system: str,
    max_tokens: int = 512,
) -> LLMRequest:
    user = f"Question: {question}\n\nContext:\n{format_context(chunks)}"
    return LLMRequest(
        custom_id=custom_id,
        system=system,
        messages=[{"role": "user", "content": user}],
        model=model,
        max_tokens=max_tokens,
        output_schema=ANSWER_SCHEMA,
        schema_version="1",
    )


def parse_answer(text: str) -> AnswerOutput:
    """Parse the schema-constrained JSON answer. Empty/refused text yields an insufficient
    answer rather than raising, so one bad row never kills a batch eval."""
    if not text.strip():
        return AnswerOutput(answer="", cited_chunk_ids=[], sufficient=False)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # A response truncated at max_tokens is partial/invalid JSON; score it insufficient
        # rather than crash the whole batch eval on one bad row (matches the extraction parser).
        return AnswerOutput(answer="", cited_chunk_ids=[], sufficient=False)
    if not isinstance(data, dict):
        return AnswerOutput(answer="", cited_chunk_ids=[], sufficient=False)
    return AnswerOutput(
        answer=str(data.get("answer", "")),
        cited_chunk_ids=[str(c) for c in data.get("cited_chunk_ids", [])],
        sufficient=bool(data.get("sufficient", False)),
    )
