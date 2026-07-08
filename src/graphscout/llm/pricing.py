"""Model pricing and cost estimation (USD per million tokens).

Standard rates as of 2026-07. The Batches API is 50% off both directions — the eval
harness runs bulk work through batches, so `batch=True` is the common path here.
"""

from __future__ import annotations

# (input_usd_per_mtok, output_usd_per_mtok)
# Sonnet 5 is at introductory pricing ($2/$10) through 2026-08-31; it reverts to $3/$15
# after. Every run in this project falls inside the intro window, so we price at intro.
PRICES: dict[str, tuple[float, float]] = {
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-sonnet-5": (2.0, 10.0),  # intro through 2026-08-31; standard is (3.0, 15.0)
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
}

BATCH_DISCOUNT = 0.5


def estimate_cost(
    model: str, input_tokens: int, output_tokens: int, *, batch: bool = False
) -> float:
    """Estimated USD cost for a call. Unknown models fall back to Opus (conservative)."""
    in_price, out_price = PRICES.get(model, PRICES["claude-opus-4-8"])
    cost = (input_tokens * in_price + output_tokens * out_price) / 1_000_000
    return cost * (BATCH_DISCOUNT if batch else 1.0)
