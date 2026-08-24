"""AgentRunner assembly: it loads the real versioned prompt, builds the tool schemas, and
delegates to the loop. No API, no DB (a stub client/driver/retriever)."""

from graphscout.agent.runner import AGENT_PROMPT, AgentRunner
from graphscout.agent.tools import FINISH
from graphscout.llm.client import AgentTurn, ToolUseBlock
from graphscout.prompt_loader import load_prompt


class _StubClient:
    def agent_turn(self, **kw):  # type: ignore[no-untyped-def]
        tu = ToolUseBlock("t", FINISH, {"answer": "42", "supporting_chunk_ids": []})
        return AgentTurn(
            [{"type": "tool_use", "id": "t", "name": FINISH, "input": tu.input}],
            "",
            [tu],
            "tool_use",
            1,
            1,
            False,
        )


def test_build_loads_prompt_and_schemas() -> None:
    runner = AgentRunner.build(
        client=_StubClient(),  # type: ignore[arg-type]
        driver=object(),
        retriever=object(),
        model="claude-sonnet-5",
    )
    system_text, system_hash = load_prompt(AGENT_PROMPT)
    assert runner.system == system_text
    assert runner.system_hash == system_hash  # stamped for provenance
    assert {t["name"] for t in runner.tools} >= {"vector_search", "graph_path", FINISH}


def test_answer_delegates_to_loop() -> None:
    runner = AgentRunner.build(
        client=_StubClient(),  # type: ignore[arg-type]
        driver=object(),
        retriever=object(),
        model="claude-sonnet-5",
    )
    res = runner.answer("what is the meaning of life?")
    assert res.answer == "42"
    assert res.finished is True
