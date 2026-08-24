"""Judge robustness: defensive parsing of score/verdict responses (no API, fake client).

The scoring batch must never die on one bad row — a truncated structured output, a refusal,
or a non-object payload all skip that row and keep the batch (same convention as
parse_answer / parse_extraction)."""

import json

from graphscout.evals.judge import Judge, JudgeItem, _safe_json, _verdict
from graphscout.llm.client import LLMResult


def _res(text: str, stop: str = "end_turn") -> LLMResult:
    return LLMResult(
        text=text, input_tokens=1, output_tokens=1, model="m", cached=True, stop_reason=stop
    )


class _FakeClient:
    """Returns canned results keyed by custom_id; the Judge only calls batch_complete."""

    def __init__(self, results: dict[str, LLMResult]) -> None:
        self._results = results

    def batch_complete(self, requests):  # type: ignore[no-untyped-def]
        return {
            r.custom_id: self._results[r.custom_id]
            for r in requests
            if r.custom_id in self._results
        }


def _item(qid: str) -> JudgeItem:
    return JudgeItem(qid, "q?", "gold", "candidate", [("p1", "evidence text")])


def _good_score() -> str:
    return json.dumps(
        {
            "correctness": 5,
            "faithfulness": 4,
            "completeness": 3,
            "citation_accuracy": 2,
            "reason": "ok",
        }
    )


def test_safe_json_handles_malformed_and_non_object() -> None:
    assert _safe_json('{"a": 1}') == {"a": 1}
    assert _safe_json('{"a": "trunc') is None  # truncated at max_tokens
    assert _safe_json("[1, 2]") is None  # non-object top level
    assert _safe_json("") is None


def test_score_skips_malformed_rows_never_raises() -> None:
    judge = Judge(
        _FakeClient(  # type: ignore[arg-type]
            {
                "q1": _res(_good_score()),
                "q2": _res('{"correctness": 5, "faithf'),  # truncated -> skipped
                "q3": _res("", stop="refusal"),  # refused -> skipped
            }
        )
    )
    scores = judge.score([_item("q1"), _item("q2"), _item("q3")])
    assert set(scores) == {"q1"}
    assert scores["q1"].correctness == 5
    assert scores["q1"].rubric_hash == judge.rubric_hash  # provenance stamped


def test_verdict_defaults_to_tie_on_missing_refused_or_malformed() -> None:
    assert _verdict(None) == "tie"
    assert _verdict(_res("", stop="refusal")) == "tie"
    assert _verdict(_res('{"verd')) == "tie"
    assert _verdict(_res('{"verdict": "A", "reason": "better"}')) == "A"
