"""Production entrypoint for the agentic arm: assemble the live client, graph, and retriever
into one callable agent, and stamp the prompt hash for run-record provenance.

`AgentRunner.build(...)` is what the eval harness (and a demo) call — it wires the Toolbox
over a Neo4j driver + a retriever, loads the versioned system prompt, and exposes `.answer()`.
Keeping construction here (not in the loop) means the loop stays a pure, testable function.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from graphscout.agent.graph_tools import GraphTools
from graphscout.agent.loop import DEFAULT_MAX_ITERS, AgentResult, run_agent
from graphscout.agent.tools import Toolbox, tool_schemas
from graphscout.llm.client import LLMClient
from graphscout.prompt_loader import load_prompt

AGENT_PROMPT = "agent.md"


@dataclass(frozen=True)
class AgentRunner:
    client: LLMClient
    toolbox: Toolbox
    model: str
    system: str
    system_hash: str  # recorded per run so two agentic runs are only comparable if it matches
    tools: list[dict[str, Any]]
    max_iters: int = DEFAULT_MAX_ITERS
    max_tokens: int = 1024

    @classmethod
    def build(
        cls,
        *,
        client: LLMClient,
        driver: Any,
        retriever: Any,
        model: str,
        max_iters: int = DEFAULT_MAX_ITERS,
        max_tokens: int = 1024,
    ) -> AgentRunner:
        system, system_hash = load_prompt(AGENT_PROMPT)
        return cls(
            client=client,
            toolbox=Toolbox(GraphTools(driver), retriever),
            model=model,
            system=system,
            system_hash=system_hash,
            tools=tool_schemas(),
            max_iters=max_iters,
            max_tokens=max_tokens,
        )

    def answer(self, question: str) -> AgentResult:
        return run_agent(
            question,
            client=self.client,
            toolbox=self.toolbox,
            system=self.system,
            tools=self.tools,
            model=self.model,
            max_iters=self.max_iters,
            max_tokens=self.max_tokens,
        )
