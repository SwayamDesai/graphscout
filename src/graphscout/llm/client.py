"""Cached, cost-aware Claude client with a Batches API runner.

- `complete()` — single cached call (dev iteration on the 10-question slice).
- `batch_complete()` — cache-aware Batches API submission at 50% price (full eval runs);
  only cache-missing requests are sent, results are cached by content key.
- `count_tokens()` / `estimate_requests_cost()` — pre-flight cost, so the harness can
  print a projection and require confirmation before spending (ADR-006).

Thinking is controlled per model for predictable cost: disabled by default on models that
support the param, adaptive when explicitly requested; omitted on models without it.
"""

from __future__ import annotations

import random
import sys
import time
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, cast

from graphscout.llm.cache import DiskCache
from graphscout.llm.pricing import estimate_cost

# Batches expire server-side at 24h; anything past that is a hang, not a slow batch. We poll
# generously but bounded, so a stuck batch raises (recoverably) instead of spinning forever.
_MAX_BATCH_POLL_SECONDS = 24 * 3600
_SUBMIT_ATTEMPTS = 4  # batches.create occasionally fails on a transient connection/SSL error

_ADAPTIVE_MODELS = {"claude-sonnet-5", "claude-opus-4-8", "claude-opus-4-7"}

# Batches expire server-side at 24h; polling past that is a hang, not patience.
_MAX_BATCH_POLL_SECONDS = 25 * 3600
_SUBMIT_ATTEMPTS = 4  # large-payload submissions hit intermittent TLS resets; retry with backoff


def _thinking_param(model: str, enabled: bool) -> dict[str, str] | None:
    if model not in _ADAPTIVE_MODELS:
        return None  # e.g. Haiku 4.5 — omit the param entirely
    return {"type": "adaptive"} if enabled else {"type": "disabled"}


@dataclass(frozen=True)
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    cached: bool
    stop_reason: str | None = None
    request_id: str | None = None

    @property
    def refused(self) -> bool:
        return self.stop_reason == "refusal"


@dataclass
class LLMRequest:
    custom_id: str
    messages: list[dict[str, Any]]
    system: str | None = None
    model: str | None = None
    max_tokens: int = 1024
    output_schema: dict[str, Any] | None = None
    schema_version: str = "1"
    thinking: bool = False
    cache_system: bool = False  # cache the (stable) system prefix — e.g. the judge rubric
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolUseBlock:
    id: str
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class AgentTurn:
    """One assistant turn of a tool-use loop. `content` is the raw assistant content blocks,
    echoed verbatim into the next request so the tool_use/tool_result pairing stays valid."""

    content: list[dict[str, Any]]
    text: str
    tool_uses: list[ToolUseBlock]
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    cached: bool


class LLMClient:
    def __init__(self, cache_dir: str, default_model: str) -> None:
        self._cache = DiskCache(cache_dir)
        self._default_model = default_model

    @cached_property
    def _client(self) -> Any:
        import anthropic

        return anthropic.Anthropic()

    # --- cache key + request params ------------------------------------------------
    def _cache_key(self, req: LLMRequest, model: str) -> str:
        return DiskCache.key(
            {
                "model": model,
                "system": req.system,
                "messages": req.messages,
                "output_schema": req.output_schema,
                "schema_version": req.schema_version,
                "thinking": req.thinking,
                "max_tokens": req.max_tokens,
            }
        )

    def _build_params(self, req: LLMRequest, model: str) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": model,
            "max_tokens": req.max_tokens,
            "messages": req.messages,
        }
        if req.system:
            # Prompt caching: a stable system prefix (the judge rubric, repeated across
            # every question in a batch) is written once then read at ~0.1x price. No
            # effect on output, so it stays out of the disk-cache key.
            if req.cache_system:
                params["system"] = [
                    {"type": "text", "text": req.system, "cache_control": {"type": "ephemeral"}}
                ]
            else:
                params["system"] = req.system
        thinking = _thinking_param(model, req.thinking)
        if thinking:
            params["thinking"] = thinking
        if req.output_schema is not None:
            params["output_config"] = {
                "format": {"type": "json_schema", "schema": req.output_schema}
            }
        return params

    # --- token counting / cost -----------------------------------------------------
    def count_tokens(self, req: LLMRequest) -> int:
        model = req.model or self._default_model
        kwargs: dict[str, Any] = {"model": model, "messages": req.messages}
        if req.system:
            kwargs["system"] = req.system
        return int(self._client.messages.count_tokens(**kwargs).input_tokens)

    def estimate_requests_cost(
        self, requests: list[LLMRequest], *, batch: bool, assumed_output_tokens: int = 400
    ) -> float:
        """Sum estimated cost across requests. Only cache-missing requests count."""
        total = 0.0
        for req in requests:
            model = req.model or self._default_model
            if self._cache.get(self._cache_key(req, model)) is not None:
                continue
            in_tok = self.count_tokens(req)
            total += estimate_cost(model, in_tok, assumed_output_tokens, batch=batch)
        return total

    def uncached_count(self, requests: list[LLMRequest]) -> int:
        """How many requests would actually be billed (cache misses). Lets a free stage assert
        that everything it needs is already cached before running, so it never spends."""
        return sum(
            1
            for req in requests
            if self._cache.get(self._cache_key(req, req.model or self._default_model)) is None
        )

    # --- cache read/write by request (used to repair a cached truncated response) ----
    def cached(self, req: LLMRequest) -> LLMResult | None:
        """The cached result for this request, or None. Read-only, never spends."""
        model = req.model or self._default_model
        hit = self._cache.get(self._cache_key(req, model))
        return LLMResult(**hit, cached=True) if hit is not None else None

    def store(self, req: LLMRequest, result: LLMResult) -> None:
        """Write `result` under `req`'s cache key. This is how a pack truncated at one
        max_tokens is repaired by a call issued at a higher max_tokens: the good response is
        stored under the *original* request's key so the normal (unchanged) build path serves
        it. Overwrites any existing entry for that key."""
        model = req.model or self._default_model
        self._cache.put(self._cache_key(req, model), _result_to_cache(result))

    # --- tool-use turn (the agent loop) --------------------------------------------
    def _agent_cache_key(
        self,
        model: str,
        system: str | None,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
        tool_choice: dict[str, Any] | None,
    ) -> str:
        # Full history + tool schemas are in the key, so a turn is served from cache only when
        # the entire conversation prefix and the tool set match — deterministic replay of a
        # completed agent run costs nothing, and any prompt/tool/schema edit is a clean miss.
        # tool_choice enters the key only when set, so pre-existing cached turns (keyed before
        # the field existed) still replay for the common unforced case.
        payload: dict[str, Any] = {
            "kind": "agent_turn",
            "model": model,
            "system": system,
            "messages": messages,
            "tools": tools,
            "max_tokens": max_tokens,
        }
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        return DiskCache.key(payload)

    def agent_turn(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 1024,
        tool_choice: dict[str, Any] | None = None,
        use_cache: bool = True,
    ) -> AgentTurn:
        """One cache-aware tool-use turn. Returns the assistant's content (text + any tool_use
        calls) for the loop to act on. Thinking is disabled for predictable cost/determinism
        (the model still reasons in text before calling a tool). No sampling params are sent —
        the current models (Sonnet 5 / Opus 4.8) reject `temperature`/`top_p`/`top_k` with a
        400; determinism comes from thinking-disabled + the disk cache instead. `tool_choice`
        lets the loop force a specific tool (e.g. `finish` on the final iteration)."""
        model = model or self._default_model
        key = self._agent_cache_key(model, system, messages, tools, max_tokens, tool_choice)
        if use_cache and (hit := self._cache.get(key)) is not None:
            return _agent_turn_from_cache(hit)

        # Prompt caching for the live loop: without it, every turn re-sends the whole growing
        # prefix (tools + system + prior turns) at full input price. A breakpoint on `system`
        # caches the tools+system prefix — byte-identical across every turn of every question, so
        # it reads at ~0.1x after the first hit; a moving breakpoint on the last message caches
        # the conversation prefix within a question's loop. Both ride on params only (added
        # below), never on the disk-cache key (`_agent_cache_key` hashes the raw system/messages),
        # so replay determinism is unaffected.
        params: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": _cache_last_message(messages),
            "tools": tools,
        }
        if system:
            params["system"] = [
                {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
            ]
        if tool_choice is not None:
            params["tool_choice"] = tool_choice
        thinking = _thinking_param(model, False)
        if thinking:
            params["thinking"] = thinking
        msg = self._client.messages.create(**params)
        turn = _parse_agent_turn(msg)
        self._cache.put(key, _agent_turn_to_cache(turn))
        return turn

    # --- single cached call --------------------------------------------------------
    def complete(self, req: LLMRequest, *, use_cache: bool = True) -> LLMResult:
        model = req.model or self._default_model
        key = self._cache_key(req, model)
        if use_cache and (hit := self._cache.get(key)) is not None:
            return LLMResult(**hit, cached=True)

        msg = self._client.messages.create(**self._build_params(req, model))
        result = _parse_message(msg, model)
        self._cache.put(key, _result_to_cache(result))
        return result

    # --- batch submission ----------------------------------------------------------
    def _submit_with_retry(self, batch_requests: list[Any]) -> Any:
        """Create the batch, retrying connection-level failures with exponential backoff.
        Motivated by a real intermittent TLS reset ('bad record mac') on large submissions that
        previously forced manual sub-batching. Only connection errors are retried — a 4xx is a
        request bug and must surface immediately. Submission is atomic server-side: a failed
        create never bills, so retrying cannot double-spend."""
        import anthropic

        for attempt in range(1, _SUBMIT_ATTEMPTS + 1):
            try:
                return self._client.messages.batches.create(requests=batch_requests)
            except anthropic.APIConnectionError:
                if attempt == _SUBMIT_ATTEMPTS:
                    raise
                delay = 2**attempt + random.uniform(0, 1)
                print(
                    f"[batch] connection error on submit (attempt {attempt}/{_SUBMIT_ATTEMPTS}); "
                    f"retrying in {delay:.0f}s",
                    file=sys.stderr,
                )
                time.sleep(delay)
        raise AssertionError("unreachable")

    def batch_complete(
        self, requests: list[LLMRequest], *, poll_seconds: int = 20
    ) -> dict[str, LLMResult]:
        """Cache-aware batch: serve hits from disk, submit only misses via the Batches API."""
        from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
        from anthropic.types.messages.batch_create_params import Request

        out: dict[str, LLMResult] = {}
        pending: list[LLMRequest] = []
        keys: dict[str, str] = {}
        for req in requests:
            model = req.model or self._default_model
            key = self._cache_key(req, model)
            keys[req.custom_id] = key
            if (hit := self._cache.get(key)) is not None:
                out[req.custom_id] = LLMResult(**hit, cached=True)
            else:
                pending.append(req)

        if not pending:
            return out

        batch_requests = [
            Request(
                custom_id=req.custom_id,
                params=cast(
                    MessageCreateParamsNonStreaming,
                    self._build_params(req, req.model or self._default_model),
                ),
            )
            for req in pending
        ]
        batch = self._submit_with_retry(batch_requests)
        # Bounded poll: batches expire server-side at 24h, so anything past that is a hang, not
        # a slow batch. On timeout we surface the batch id — results stay retrievable for 29
        # days, so the run is recoverable without resubmitting (and re-billing) the misses.
        deadline = time.monotonic() + _MAX_BATCH_POLL_SECONDS
        while self._client.messages.batches.retrieve(batch.id).processing_status != "ended":
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"batch {batch.id} did not end within {_MAX_BATCH_POLL_SECONDS}s; "
                    "results remain retrievable by id for 29 days — do not resubmit blindly."
                )
            time.sleep(poll_seconds)

        model_by_id = {req.custom_id: (req.model or self._default_model) for req in pending}
        failed: list[tuple[str, str]] = []
        for entry in self._client.messages.batches.results(batch.id):
            if entry.result.type != "succeeded":
                failed.append((entry.custom_id, entry.result.type))  # surfaced, not swallowed
                continue
            result = _parse_message(entry.result.message, model_by_id[entry.custom_id])
            self._cache.put(keys[entry.custom_id], _result_to_cache(result))
            out[entry.custom_id] = result
        if failed:
            shown = ", ".join(f"{cid}:{t}" for cid, t in failed[:5])
            suffix = " ..." if len(failed) > 5 else ""
            print(
                f"[batch {batch.id}] {len(failed)} not succeeded: {shown}{suffix}", file=sys.stderr
            )
        return out


def _parse_message(msg: Any, model: str) -> LLMResult:
    text = ""
    if msg.stop_reason != "refusal":
        text = next((b.text for b in msg.content if b.type == "text"), "")
    return LLMResult(
        text=text,
        input_tokens=int(msg.usage.input_tokens),
        output_tokens=int(msg.usage.output_tokens),
        model=model,
        cached=False,
        stop_reason=msg.stop_reason,
        request_id=getattr(msg, "_request_id", None),
    )


def _result_to_cache(r: LLMResult) -> dict[str, Any]:
    return {
        "text": r.text,
        "input_tokens": r.input_tokens,
        "output_tokens": r.output_tokens,
        "model": r.model,
        "stop_reason": r.stop_reason,
        "request_id": r.request_id,
    }


_EPHEMERAL = {"type": "ephemeral"}


def _cache_last_message(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy `messages` with a cache_control breakpoint on the last message's last content block,
    so each turn reads the prior conversation from cache instead of re-billing it. Copies are
    shallow-but-sufficient (the mutated message and its block list are fresh), so the caller's
    original message list — and the disk-cache key derived from it — is untouched. A string
    content is promoted to a text block, since cache_control attaches to blocks, not strings."""
    if not messages:
        return messages
    out = list(messages)
    last = dict(out[-1])
    content = last["content"]
    if isinstance(content, str):
        last["content"] = [{"type": "text", "text": content, "cache_control": _EPHEMERAL}]
    else:
        blocks = [dict(b) for b in content]
        blocks[-1] = {**blocks[-1], "cache_control": _EPHEMERAL}
        last["content"] = blocks
    out[-1] = last
    return out


def _parse_agent_turn(msg: Any) -> AgentTurn:
    content: list[dict[str, Any]] = []
    text_parts: list[str] = []
    tool_uses: list[ToolUseBlock] = []
    for block in msg.content:
        if block.type == "text":
            text_parts.append(block.text)
            content.append({"type": "text", "text": block.text})
        elif block.type == "tool_use":
            tool_input = dict(block.input)
            tool_uses.append(ToolUseBlock(id=block.id, name=block.name, input=tool_input))
            content.append(
                {"type": "tool_use", "id": block.id, "name": block.name, "input": tool_input}
            )
    return AgentTurn(
        content=content,
        text="".join(text_parts),
        tool_uses=tool_uses,
        stop_reason=msg.stop_reason,
        input_tokens=int(msg.usage.input_tokens),
        output_tokens=int(msg.usage.output_tokens),
        cached=False,
    )


def _agent_turn_to_cache(t: AgentTurn) -> dict[str, Any]:
    return {
        "content": t.content,
        "text": t.text,
        "tool_uses": [{"id": u.id, "name": u.name, "input": u.input} for u in t.tool_uses],
        "stop_reason": t.stop_reason,
        "input_tokens": t.input_tokens,
        "output_tokens": t.output_tokens,
    }


def _agent_turn_from_cache(d: dict[str, Any]) -> AgentTurn:
    return AgentTurn(
        content=d["content"],
        text=d["text"],
        tool_uses=[ToolUseBlock(u["id"], u["name"], u["input"]) for u in d["tool_uses"]],
        stop_reason=d["stop_reason"],
        input_tokens=d["input_tokens"],
        output_tokens=d["output_tokens"],
        cached=True,
    )
