"""Orchestration-loop tests: a scripted fake tool-use client drives the loop through tool
calls → finish, so the routing, tool_result feeding, grounding check, error handling, and
iteration cap are all exercised with no API spend."""

from graphscout.agent.loop import DEFAULT_MAX_ITERS, run_agent
from graphscout.agent.tools import FINISH, ToolOutcome
from graphscout.llm.client import AgentTurn, ToolUseBlock


def _turn(tool_uses: list[ToolUseBlock], text: str = "") -> AgentTurn:
    content: list[dict] = []
    if text:
        content.append({"type": "text", "text": text})
    for u in tool_uses:
        content.append({"type": "tool_use", "id": u.id, "name": u.name, "input": u.input})
    stop = "tool_use" if tool_uses else "end_turn"
    return AgentTurn(content, text, tool_uses, stop, input_tokens=10, output_tokens=5, cached=False)


class _ScriptedClient:
    """Yields pre-scripted assistant turns in order, ignoring the conversation (we assert the
    loop's behavior, not the model's). Records how many turns it served."""

    def __init__(self, turns: list[AgentTurn]) -> None:
        self._turns = turns
        self.calls = 0
        self.seen_messages: list[list[dict]] = []
        self.tool_choices: list[dict | None] = []

    def agent_turn(self, *, messages, tools, **kw) -> AgentTurn:  # type: ignore[no-untyped-def]
        self.seen_messages.append(list(messages))
        self.tool_choices.append(kw.get("tool_choice"))
        turn = self._turns[self.calls]
        self.calls += 1
        return turn


class _StubToolbox:
    def __init__(self, outcomes: dict[str, ToolOutcome], raises: set[str] | None = None) -> None:
        self._outcomes = outcomes
        self._raises = raises or set()
        self.ran: list[str] = []

    def run(self, name: str, tool_input: dict) -> ToolOutcome:
        self.ran.append(name)
        if name in self._raises:
            raise RuntimeError("boom")
        return self._outcomes[name]


def _run(client, toolbox, **kw):  # type: ignore[no-untyped-def]
    return run_agent(
        "q?", client=client, toolbox=toolbox, system="sys", tools=[{"name": "x"}], **kw
    )


def test_happy_path_routes_tool_then_finishes_grounded() -> None:
    client = _ScriptedClient(
        [
            _turn([ToolUseBlock("t1", "graph_neighbors", {"entity": "Egypt"})]),
            _turn(
                [ToolUseBlock("t2", FINISH, {"answer": "Cairo", "supporting_chunk_ids": ["c1"]})]
            ),
        ]
    )
    toolbox = _StubToolbox({"graph_neighbors": ToolOutcome("Egypt -> Cairo", ("c1", "c2"))})
    res = _run(client, toolbox)

    assert res.answer == "Cairo"
    assert res.finished and res.stop == "finish"
    assert res.grounded is True  # cited c1 was gathered
    assert res.gathered_provenance == ("c1", "c2")
    assert toolbox.ran == ["graph_neighbors"]
    assert res.iterations == 2
    assert res.billed_input_tokens == 20  # two turns, 10 each


def test_second_message_carries_tool_result() -> None:
    client = _ScriptedClient(
        [
            _turn([ToolUseBlock("t1", "vector_search", {"query": "x"})]),
            _turn([ToolUseBlock("t2", FINISH, {"answer": "a", "supporting_chunk_ids": []})]),
        ]
    )
    toolbox = _StubToolbox({"vector_search": ToolOutcome("hit", ("c9",))})
    _run(client, toolbox)
    # the 2nd turn's messages must include the tool_result echoing t1
    second = client.seen_messages[1]
    tool_result_msg = second[-1]
    assert tool_result_msg["role"] == "user"
    block = tool_result_msg["content"][0]
    assert block["type"] == "tool_result" and block["tool_use_id"] == "t1"


def test_ungrounded_citation_is_flagged() -> None:
    client = _ScriptedClient(
        [
            _turn([ToolUseBlock("t1", "vector_search", {"query": "x"})]),
            _turn(
                [ToolUseBlock("t2", FINISH, {"answer": "z", "supporting_chunk_ids": ["c1", "cX"]})]
            ),
        ]
    )
    toolbox = _StubToolbox({"vector_search": ToolOutcome("hit", ("c1",))})
    res = _run(client, toolbox)
    assert res.grounded is False
    assert res.ungrounded_ids == ("cX",)  # cX was never returned by a tool


def test_finish_with_no_citations_is_ungrounded_but_finished() -> None:
    client = _ScriptedClient(
        [_turn([ToolUseBlock("t1", FINISH, {"answer": "unknown", "supporting_chunk_ids": []})])]
    )
    res = _run(client, _StubToolbox({}))
    assert res.finished is True
    assert res.grounded is False  # an honest decline cites nothing


def test_tool_error_is_fed_back_not_raised() -> None:
    client = _ScriptedClient(
        [
            _turn([ToolUseBlock("t1", "graph_path", {"src": "A", "dst": "B"})]),
            _turn([ToolUseBlock("t2", FINISH, {"answer": "a", "supporting_chunk_ids": []})]),
        ]
    )
    toolbox = _StubToolbox({}, raises={"graph_path"})
    res = _run(client, toolbox)  # must not raise
    assert res.finished is True
    err_block = client.seen_messages[1][-1]["content"][0]
    assert err_block["is_error"] is True
    assert "tool error" in err_block["content"]
    assert res.tool_calls[0].is_error is True


def test_prose_answer_without_finish_is_accepted_ungrounded() -> None:
    client = _ScriptedClient([_turn([], text="The answer is Paris.")])
    res = _run(client, _StubToolbox({}))
    assert res.answer == "The answer is Paris."
    assert res.finished is False and res.stop == "no_tool"
    assert res.grounded is False


def test_iteration_cap_stops_a_looping_agent() -> None:
    # Never calls finish — always requests another tool. Loop must stop at the cap.
    looping = [_turn([ToolUseBlock(f"t{i}", "vector_search", {"query": "x"})]) for i in range(20)]
    client = _ScriptedClient(looping)
    toolbox = _StubToolbox({"vector_search": ToolOutcome("hit", ("c1",))})
    res = _run(client, toolbox, max_iters=3)
    assert res.finished is False and res.stop == "max_iters"
    assert res.iterations == 3
    assert client.calls == 3


def test_default_iteration_cap() -> None:
    assert DEFAULT_MAX_ITERS == 8


def test_final_iteration_forces_finish() -> None:
    # Iteration 1: normal exploration. Iteration 2 (== max_iters): the loop must force the
    # finish tool so gathered evidence becomes an answer instead of dying at the cap.
    client = _ScriptedClient(
        [
            _turn([ToolUseBlock("t1", "vector_search", {"query": "x"})]),
            _turn([ToolUseBlock("t2", FINISH, {"answer": "a", "supporting_chunk_ids": ["c1"]})]),
        ]
    )
    toolbox = _StubToolbox({"vector_search": ToolOutcome("hit", ("c1",))})
    res = _run(client, toolbox, max_iters=2)
    assert client.tool_choices == [None, {"type": "tool", "name": FINISH}]
    assert res.finished is True and res.stop == "finish"
    assert res.grounded is True


def test_countdown_note_injected_when_budget_low() -> None:
    # max_iters=3: after iteration 1 there are 2 calls left -> the tool-results message must
    # carry the countdown note so the model can pace itself.
    client = _ScriptedClient(
        [
            _turn([ToolUseBlock("t1", "vector_search", {"query": "x"})]),
            _turn([ToolUseBlock("t2", FINISH, {"answer": "a", "supporting_chunk_ids": []})]),
        ]
    )
    toolbox = _StubToolbox({"vector_search": ToolOutcome("hit", ("c1",))})
    _run(client, toolbox, max_iters=3)
    second_call_msgs = client.seen_messages[1]
    blocks = second_call_msgs[-1]["content"]
    assert blocks[0]["type"] == "tool_result"  # tool results stay first
    note = [b for b in blocks if b.get("type") == "text"]
    assert note and "2 tool call(s) remaining" in note[0]["text"]
