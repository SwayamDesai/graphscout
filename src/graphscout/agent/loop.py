"""Phase 5 agentic orchestrator (arm 3): decompose → route across tools → self-verify.

The loop drives a tool-use conversation. The model picks a tool; we run it and feed the
result back as a tool_result; repeat until the model calls `finish` — or we hit the iteration
cap, which bounds cost and stops a stuck agent from looping forever.

Grounding is verified after `finish`: the answer's cited chunk ids must be a subset of the
provenance the tool calls actually returned. An answer that cites evidence never gathered is
flagged `grounded=False` — that signal is what the eval scores the agentic arm's honesty on.

The loop takes its client and toolbox as protocols, so it unit-tests against a scripted fake
tool-use client with no API spend; only a real LLMClient.agent_turn costs money.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from graphscout.agent.tools import FINISH, ToolOutcome, accumulate_provenance
from graphscout.llm.client import AgentTurn
from graphscout.observability.tracing import span


class _TurnClient(Protocol):
    def agent_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system: str | None = ...,
        model: str | None = ...,
        max_tokens: int = ...,
        tool_choice: dict[str, Any] | None = ...,
        use_cache: bool = ...,
    ) -> AgentTurn: ...


class _Toolbox(Protocol):
    def run(self, name: str, tool_input: dict[str, Any]) -> ToolOutcome: ...


@dataclass(frozen=True)
class ToolCall:
    """One executed tool call, for the trace / run record."""

    name: str
    input: dict[str, Any]
    result_text: str
    is_error: bool = False


@dataclass(frozen=True)
class AgentResult:
    answer: str
    supporting_chunk_ids: tuple[str, ...]
    grounded: bool  # cited ids are non-empty and ⊆ gathered provenance
    ungrounded_ids: tuple[str, ...]  # cited ids with no backing tool evidence
    iterations: int
    finished: bool  # reached `finish` (vs hit the iteration cap / stopped early)
    tool_calls: tuple[ToolCall, ...]
    gathered_provenance: tuple[str, ...]
    billed_input_tokens: int  # cache-miss turns only (real cost)
    billed_output_tokens: int
    stop: str = ""  # why the loop ended: "finish" | "max_iters" | "no_tool"


DEFAULT_MAX_ITERS = 8


def run_agent(
    question: str,
    *,
    client: _TurnClient,
    toolbox: _Toolbox,
    system: str,
    tools: list[dict[str, Any]],
    model: str | None = None,
    max_iters: int = DEFAULT_MAX_ITERS,
    max_tokens: int = 1024,
) -> AgentResult:
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    outcomes: list[ToolOutcome] = []
    tool_calls: list[ToolCall] = []
    billed_in = billed_out = 0

    with span("agent", question=question) as agent_span:
        for iteration in range(1, max_iters + 1):
            # Convergence controls (52/150 dev_eval questions once hit the cap with the answer
            # in hand and scored 0): on the final iteration, force `finish` so the gathered
            # evidence is always converted into an answer instead of discarded.
            force_finish = iteration == max_iters
            turn = client.agent_turn(
                messages=messages,
                tools=tools,
                system=system,
                model=model,
                max_tokens=max_tokens,
                tool_choice={"type": "tool", "name": FINISH} if force_finish else None,
            )
            if not turn.cached:
                billed_in += turn.input_tokens
                billed_out += turn.output_tokens
            messages.append({"role": "assistant", "content": turn.content})

            if not turn.tool_uses:
                # Model answered in prose without calling finish — accept the text, but it cited
                # nothing, so it is ungrounded by construction.
                return _result(
                    answer=turn.text.strip(),
                    cited=(),
                    outcomes=outcomes,
                    iterations=iteration,
                    finished=False,
                    tool_calls=tool_calls,
                    billed_in=billed_in,
                    billed_out=billed_out,
                    stop="no_tool",
                )

            tool_results: list[dict[str, Any]] = []
            for call in turn.tool_uses:
                if call.name == FINISH:
                    cited = tuple(str(c) for c in call.input.get("supporting_chunk_ids", []))
                    result = _result(
                        answer=str(call.input.get("answer", "")),
                        cited=cited,
                        outcomes=outcomes,
                        iterations=iteration,
                        finished=True,
                        tool_calls=tool_calls,
                        billed_in=billed_in,
                        billed_out=billed_out,
                        stop="finish",
                    )
                    agent_span.update(output={"answer": result.answer, "grounded": result.grounded})
                    return result

                outcome, is_error = _run_tool(toolbox, call.name, call.input)
                if not is_error:
                    outcomes.append(outcome)
                tool_calls.append(ToolCall(call.name, call.input, outcome.text, is_error))
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": call.id,
                        "content": outcome.text,
                        **({"is_error": True} if is_error else {}),
                    }
                )
            # Countdown so the model can pace itself instead of exploring into the cap ("a
            # limited number of tool calls" alone proved too vague — see run records).
            remaining = max_iters - iteration
            if 0 < remaining <= 2:
                tool_results.append(
                    {
                        "type": "text",
                        "text": (
                            f"[system note] {remaining} tool call(s) remaining. Call finish "
                            "with your best-supported answer and its supporting chunk ids "
                            "before they run out."
                        ),
                    }
                )
            messages.append({"role": "user", "content": tool_results})

    # Exhausted the iteration budget without finishing.
    return _result(
        answer="",
        cited=(),
        outcomes=outcomes,
        iterations=max_iters,
        finished=False,
        tool_calls=tool_calls,
        billed_in=billed_in,
        billed_out=billed_out,
        stop="max_iters",
    )


def _run_tool(toolbox: _Toolbox, name: str, tool_input: dict[str, Any]) -> tuple[ToolOutcome, bool]:
    """Run a tool, converting any failure into an error tool_result the model can recover from
    (a bad tool call must not crash the whole eval run)."""
    with span("tool", tool=name, tool_input=tool_input) as tool_span:
        try:
            outcome = toolbox.run(name, tool_input)
            tool_span.update(output={"chars": len(outcome.text)})
            return outcome, False
        except Exception as exc:  # surfaced to the model as an error result, not swallowed
            return ToolOutcome(f"tool error: {exc}"), True


def _result(
    *,
    answer: str,
    cited: tuple[str, ...],
    outcomes: list[ToolOutcome],
    iterations: int,
    finished: bool,
    tool_calls: list[ToolCall],
    billed_in: int,
    billed_out: int,
    stop: str,
) -> AgentResult:
    gathered = accumulate_provenance(outcomes)
    gathered_set = set(gathered)
    ungrounded = tuple(c for c in cited if c not in gathered_set)
    grounded = bool(cited) and not ungrounded
    return AgentResult(
        answer=answer,
        supporting_chunk_ids=cited,
        grounded=grounded,
        ungrounded_ids=ungrounded,
        iterations=iterations,
        finished=finished,
        tool_calls=tuple(tool_calls),
        gathered_provenance=gathered,
        billed_input_tokens=billed_in,
        billed_output_tokens=billed_out,
        stop=stop,
    )
