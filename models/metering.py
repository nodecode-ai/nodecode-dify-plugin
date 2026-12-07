"""Tiered prompt-cache cost metering and pre-flight budget guardrails for Nodecode."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP

from dify_plugin.entities.model.llm import LLMUsage
from dify_plugin.errors.model import InvokeBadRequestError

MILLION = Decimal("1000000")
PRICE_UNIT = Decimal("0.000001")
QUANT = Decimal("0.0000001")

# Live pricing from https://api.nodecode.ai/v1/models for nodecode-cyber-v1
CYBER_V1_INPUT_PER_MILLION = Decimal("0.33")
CYBER_V1_CACHED_INPUT_PER_MILLION = Decimal("0.009")
CYBER_V1_OUTPUT_PER_MILLION = Decimal("1.32")
CYBER_V1_LONG_CONTEXT_THRESHOLD = 262_144
CYBER_V1_LONG_CONTEXT_CACHED_MULTIPLIER = Decimal("4")


@dataclass(frozen=True)
class ModelRates:
    input_per_million: Decimal
    cached_input_per_million: Decimal
    output_per_million: Decimal
    long_context_threshold: int
    long_context_cached_multiplier: Decimal


MODEL_RATES: dict[str, ModelRates] = {
    "nodecode-cyber-v1": ModelRates(
        input_per_million=CYBER_V1_INPUT_PER_MILLION,
        cached_input_per_million=CYBER_V1_CACHED_INPUT_PER_MILLION,
        output_per_million=CYBER_V1_OUTPUT_PER_MILLION,
        long_context_threshold=CYBER_V1_LONG_CONTEXT_THRESHOLD,
        long_context_cached_multiplier=CYBER_V1_LONG_CONTEXT_CACHED_MULTIPLIER,
    ),
}


def rates_for_model(model: str) -> ModelRates:
    return MODEL_RATES.get(model, MODEL_RATES["nodecode-cyber-v1"])


def _quantize(value: Decimal) -> Decimal:
    return value.quantize(QUANT, rounding=ROUND_HALF_UP)


def estimate_input_cost_usd(model: str, input_count: int) -> Decimal:
    """Compute worst-case (uncached) pre-flight input cost in USD."""
    rates = rates_for_model(model)
    safe_count = max(0, int(input_count))
    cost = (Decimal(safe_count) * rates.input_per_million) / MILLION
    return _quantize(cost)


def enforce_budget_cap(model: str, input_count: int, max_cost_usd: Decimal | None) -> None:
    """Abort before hitting the network if uncached input cost exceeds the cap."""
    if max_cost_usd is None:
        return
    estimated = estimate_input_cost_usd(model, input_count)
    if estimated > max_cost_usd:
        raise InvokeBadRequestError(
            f"Estimated input cost (${estimated} USD for ~{input_count} input units) "
            f"exceeds configured max_cost_per_request_usd (${max_cost_usd} USD)."
        )


def compute_usage(
    model: str,
    input_count: int,
    output_count: int,
    cached_input_count: int = 0,
    latency: float = 0.0,
) -> LLMUsage:
    """Compute exact LLMUsage accounting for cached vs uncached input tiers."""
    rates = rates_for_model(model)
    safe_in = max(0, int(input_count))
    safe_out = max(0, int(output_count))
    safe_cached = min(safe_in, max(0, int(cached_input_count)))
    uncached_in = safe_in - safe_cached

    cached_rate = rates.cached_input_per_million
    if safe_in > rates.long_context_threshold:
        cached_rate = cached_rate * rates.long_context_cached_multiplier

    input_cost = _quantize(
        (Decimal(uncached_in) * rates.input_per_million + Decimal(safe_cached) * cached_rate)
        / MILLION
    )
    output_cost = _quantize((Decimal(safe_out) * rates.output_per_million) / MILLION)
    total_cost = _quantize(input_cost + output_cost)

    if safe_in > 0:
        effective_input_rate = _quantize((input_cost * MILLION) / Decimal(safe_in))
    else:
        effective_input_rate = rates.input_per_million

    usage = LLMUsage(
        prompt_tokens=safe_in,
        prompt_unit_price=effective_input_rate,
        prompt_price_unit=PRICE_UNIT,
        prompt_price=input_cost,
        completion_tokens=safe_out,
        completion_unit_price=rates.output_per_million,
        completion_price_unit=PRICE_UNIT,
        completion_price=output_cost,
        total_tokens=safe_in + safe_out,
        total_price=total_cost,
        currency="USD",
        latency=max(0.0, float(latency)),
    )
    return usage


def extract_usage_counts(raw_usage: dict | None) -> tuple[int, int, int]:
    """Extract (input_count, output_count, cached_input_count) from API usage JSON."""
    if not isinstance(raw_usage, dict):
        return 0, 0, 0
    in_count = int(raw_usage.get("prompt_tokens") or 0)
    out_count = int(raw_usage.get("completion_tokens") or 0)
    details = raw_usage.get("prompt_tokens_details")
    cached = 0
    if isinstance(details, dict):
        cached = int(details.get("cached_tokens") or 0)
    return in_count, out_count, cached
