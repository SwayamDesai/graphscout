"""LLM layer: a cached, cost-aware Claude client with a Batches API runner.

Every spend-guardrail from ADR-006 lives here: disk caching (nothing paid for twice),
pre-flight cost estimation via count_tokens, and batch submission at 50% price.
"""

from graphscout.llm.client import LLMClient, LLMResult
from graphscout.llm.pricing import estimate_cost

__all__ = ["LLMClient", "LLMResult", "estimate_cost"]
