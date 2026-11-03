"""Bedrock on-demand prices, so `llm_calls.cost_usd` (and the daily cap) uses real rates.

Source: the AWS Price List API (AmazonBedrock and AmazonBedrockFoundationModels offers,
us-east-1), checked 2026-10-27. `us.` cross-region profiles cost the same as the base model
for Nova 1 and 10% more than `global.` for Nova 2 / Claude 4.5. Re-check when adding a model.
"""

import logging
from dataclasses import dataclass
from decimal import Decimal

logger = logging.getLogger(__name__)

PER_MILLION = Decimal(1_000_000)


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1M tokens."""

    input: Decimal
    output: Decimal
    cache_read: Decimal = Decimal(0)
    cache_write: Decimal = Decimal(0)


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


def _price(input_: str, output: str, cache_read: str = "0", cache_write: str = "0") -> ModelPrice:
    return ModelPrice(Decimal(input_), Decimal(output), Decimal(cache_read), Decimal(cache_write))


_NOVA_MICRO = _price("0.035", "0.14", "0.00875")
_NOVA_LITE = _price("0.06", "0.24", "0.015")
_NOVA_PRO = _price("0.80", "3.20", "0.20")

PRICES: dict[str, ModelPrice] = {
    "amazon.nova-micro-v1:0": _NOVA_MICRO,
    "us.amazon.nova-micro-v1:0": _NOVA_MICRO,
    "amazon.nova-lite-v1:0": _NOVA_LITE,
    "us.amazon.nova-lite-v1:0": _NOVA_LITE,
    "amazon.nova-pro-v1:0": _NOVA_PRO,
    "us.amazon.nova-pro-v1:0": _NOVA_PRO,
    "us.amazon.nova-2-lite-v1:0": _price("0.33", "2.75", "0.0825"),
    "global.amazon.nova-2-lite-v1:0": _price("0.30", "2.50", "0.075"),
    # Sold through AWS Marketplace: promotional credits may not cover it.
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": _price("1.10", "5.50", "0.11", "1.375"),
    "global.anthropic.claude-haiku-4-5-20251001-v1:0": _price("1.00", "5.00", "0.10", "1.25"),
    # Moonshot on Bedrock (us-east-1 price list, checked 2026-10-28; no prompt caching listed).
    # The only third-party models probed that honour a forced named toolChoice; DeepSeek, Qwen3
    # and MiniMax ignore or reject it, so they can't run behind `ConverseBackend`.
    "moonshot.kimi-k2-thinking": _price("0.60", "2.50"),
    "moonshotai.kimi-k2.5": _price("0.60", "3.00"),
}


def is_priced(model: str) -> bool:
    return model in PRICES


def supports_caching(model: str) -> bool:
    """Whether Bedrock prices (and so offers) prompt caching for `model`. Converse rejects a
    `cachePoint` with AccessDeniedException on models without it (e.g. Kimi). An unpriced model
    still gets one (only local runs reach Bedrock with it)."""
    price = PRICES.get(model)
    return price is None or price.cache_read > 0


def cost_usd(model: str, usage: Usage) -> Decimal:
    """Cost of one call. Bedrock reports cache reads/writes separately from `input_tokens`."""
    price = PRICES.get(model)
    if price is None:
        logger.warning("no price for model %s; recording cost 0", model)
        return Decimal(0)
    total = (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_read_tokens * price.cache_read
        + usage.cache_write_tokens * price.cache_write
    )
    return (total / PER_MILLION).quantize(Decimal("0.000001"))
