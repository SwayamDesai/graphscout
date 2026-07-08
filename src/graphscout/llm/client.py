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

import sys
import time
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, cast

from graphscout.llm.cache import DiskCache
from graphscout.llm.pricing import estimate_cost

_ADAPTIVE_MODELS = {"claude-sonnet-5", "claude-opus-4-8", "claude-opus-4-7"}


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

        batch = self._client.messages.batches.create(
            requests=[
                Request(
                    custom_id=req.custom_id,
                    params=cast(
                        MessageCreateParamsNonStreaming,
                        self._build_params(req, req.model or self._default_model),
                    ),
                )
                for req in pending
            ]
        )
        while self._client.messages.batches.retrieve(batch.id).processing_status != "ended":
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
