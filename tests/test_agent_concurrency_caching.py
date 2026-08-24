"""Two production-hardening behaviors, tested with fakes (no API, no DB, $0):
1. prompt-cache breakpoints on the agent turn's system + growing conversation;
2. the agentic eval's concurrent, error-isolated question map.
"""

import threading
import time

from graphscout.agent.loop import AgentResult
from graphscout.evals.dataset import EvalQuestion
from graphscout.evals.harness import _map_agentic, _score_agentic_row
from graphscout.llm.client import _cache_last_message


# --- prompt caching -----------------------------------------------------------------------
def test_cache_last_message_marks_string_content_as_block() -> None:
    messages = [{"role": "user", "content": "the question"}]
    out = _cache_last_message(messages)
    block = out[-1]["content"][0]
    assert block == {
        "type": "text",
        "text": "the question",
        "cache_control": {"type": "ephemeral"},
    }
    # original is untouched (so the disk-cache key derived from it stays stable)
    assert messages[-1]["content"] == "the question"


def test_cache_last_message_marks_last_block_of_list_content() -> None:
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": [{"type": "text", "text": "thinking"}]},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": "r1"},
                {"type": "tool_result", "tool_use_id": "b", "content": "r2"},
            ],
        },
    ]
    out = _cache_last_message(messages)
    blocks = out[-1]["content"]
    assert "cache_control" not in blocks[0]  # only the LAST block carries the breakpoint
    assert blocks[-1]["cache_control"] == {"type": "ephemeral"}
    # earlier messages and the original last message are untouched
    assert "cache_control" not in out[1]["content"][0]
    assert "cache_control" not in messages[-1]["content"][-1]


def test_cache_last_message_empty_is_noop() -> None:
    assert _cache_last_message([]) == []


# --- concurrent, error-isolated question map ----------------------------------------------
class _Q:
    def __init__(self, qid: str) -> None:
        self.qid = qid
        self.hop_count = 2


def test_map_agentic_serial_preserves_order_and_sums() -> None:
    qs = [_Q(f"q{i}") for i in range(5)]

    def work(q):  # type: ignore[no-untyped-def]
        return {"qid": q.qid, "em": 1.0}, 0.10

    scored = _map_agentic(qs, work, concurrency=1)
    assert [row["qid"] for row, _ in scored] == ["q0", "q1", "q2", "q3", "q4"]
    assert round(sum(c for _, c in scored), 2) == 0.50


def test_map_agentic_concurrent_preserves_order_and_runs_in_parallel() -> None:
    qs = [_Q(f"q{i}") for i in range(6)]
    active = 0
    peak = 0
    lock = threading.Lock()

    def work(q):  # type: ignore[no-untyped-def]
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)  # hold the "turn" so workers genuinely overlap
        with lock:
            active -= 1
        return {"qid": q.qid, "em": 0.0}, 0.0

    scored = _map_agentic(qs, work, concurrency=3)
    assert [row["qid"] for row, _ in scored] == [f"q{i}" for i in range(6)]  # input order
    assert peak >= 2  # proves real concurrency, not accidental serialization


def test_map_agentic_isolates_one_failing_question() -> None:
    qs = [_Q("ok1"), _Q("boom"), _Q("ok2")]

    def work(q):  # type: ignore[no-untyped-def]
        if q.qid == "boom":
            raise RuntimeError("simulated agent failure")
        return {"qid": q.qid, "em": 1.0}, 0.10

    scored = _map_agentic(qs, work, concurrency=2)
    by_qid = {row["qid"]: row for row, _ in scored}
    assert by_qid["ok1"]["em"] == 1.0 and by_qid["ok2"]["em"] == 1.0  # survivors scored
    assert by_qid["boom"]["em"] == 0.0 and by_qid["boom"]["finished"] == 0.0  # failure zeroed
    assert round(sum(c for _, c in scored), 2) == 0.20  # failed question contributes $0


def test_agentic_scoring_separates_gathered_from_final_citations() -> None:
    q = EvalQuestion(
        qid="q",
        question="Which city?",
        answer="Paris",
        answer_aliases=(),
        gold_chunk_sets=(("gold1",), ("gold2",)),
        hop_count=2,
    )
    res = AgentResult(
        answer="Paris",
        supporting_chunk_ids=("gold1", "distractor"),
        grounded=True,
        ungrounded_ids=(),
        iterations=3,
        finished=True,
        tool_calls=(),
        gathered_provenance=("gold1", "gold2", "distractor"),
        billed_input_tokens=0,
        billed_output_tokens=0,
        stop="finish",
    )

    row = _score_agentic_row(q, res)

    assert row["evidence_recall"] == 1.0  # the agent found both gold hops while exploring
    assert row["evidence_all_support"] == 1.0
    assert row["cited_recall"] == 0.5  # but the final answer cited only one gold hop
    assert row["cited_all_support"] == 0.0
    assert row["cited_precision"] == 0.5  # one useful citation, one distractor
    assert row["valid_answer"] == 1.0
