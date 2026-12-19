# Nodecode Model Provider for Dify

First-party Dify model provider plugin for **[Nodecode Cyber v1](https://nodecode.ai/cyber)** (`nodecode-cyber-v1`), Foresight Labs' abliterated, uncensored DeepSeek V4.1 Flash 1214 API with a 1,048,576-token context window, native vision, multi-tool calling, and [memory-only zero data retention (ZDR)](https://nodecode.ai/zero-data-retention).

- **Source repository:** <https://github.com/nodecode-ai/nodecode-dify-plugin>
- **Model card:** <https://nodecode.ai/cyber>
- **API documentation:** <https://nodecode.ai/docs/cyber>
- **Pricing:** <https://nodecode.ai/docs/pricing>
- **Privacy & ZDR:** <https://nodecode.ai/zero-data-retention>
- **Maintainer:** [Foresight Labs](https://nodecode.ai/) (Netherlands, EU, GDPR compliant) - `hi@nodecode.ai`

## Why a dedicated Nodecode plugin

Rather than acting as a thin proxy wrapper, this plugin implements first-party capabilities tailored to Cyber v1 workflows in Dify:

- **Native Cyber v1 reasoning stream:** Cyber v1 emits chain-of-thought in `message.reasoning` / `delta.reasoning`. This plugin streams reasoning cleanly into Dify's `<think>` UI when `include_thinking` is enabled, or strips reasoning cleanly when disabled for strict JSON or parser workflow nodes.
- **Prompt caching & accurate tiered metering:** Supports provider-level `default_prompt_cache_key` and per-node `prompt_cache_key` overrides to pin KV prefix cache affinity across long agent loops, and calculates exact `LLMUsage` USD cost from `usage.prompt_tokens_details.cached_tokens` (`$0.33/M` uncached input, `$0.009/M` cached input, `4x` cached multiplier above `262,144` prompt tokens, `$1.32/M` output).
- **Pre-flight per-request cost guardrail:** Optional `max_cost_per_request_usd` setting estimates uncached input cost before calling the API and aborts runaway 1M-context prompts before credits are spent.
- **Retry resilience:** Configurable `request_timeout` (`10-600s`, default `180s`) and `max_retries` (`0-5`, default `2`) with capped exponential backoff, jitter, and `Retry-After` honoring on HTTP `429`, `502`, `503`, and `504`.
- **Fixed-endpoint security & ZDR hygiene:** Communicates only with `https://api.nodecode.ai/v1` over HTTPS with explicit connect/read timeouts and sanitized errors that never leak prompts or API keys.

## Required APIs and Credentials

- **API key (`api_key`, required):** Create a pay-per-token Nodecode API key (`sk-nc-...`) via the [Cyber v1 documentation](https://nodecode.ai/docs/cyber).
- **Endpoint:** Fixed to `https://api.nodecode.ai/v1` (`GET /v1/models` for key validation, `POST /v1/chat/completions` for inference).

## Connection Requirements

- Outbound HTTPS access to `api.nodecode.ai` on TCP port `443`.
- No inbound ports, webhooks, or custom proxy configuration required.

## Setup and Installation

1. Install **Nodecode** from the Dify Marketplace (or upload the `.difypkg` release artifact in self-hosted Dify).
2. In Dify, open **Settings -> Model Provider -> Nodecode**.
3. Enter your **API Key** (`sk-nc-...`).
4. Optionally configure:
   - **Default Prompt Cache Key:** a stable string to share prefix cache hits across agent turns.
   - **Max Input Cost per Request (USD):** e.g. `0.25` to block oversized prompts pre-flight.
   - **Request Timeout (seconds):** `10` to `600` (default `180`).
   - **Max Retries on 429/5xx:** `0` to `5` (default `2`).
5. Save to validate your credentials against `https://api.nodecode.ai/v1/models`.

## Usage Examples

- **Agent & Security Workflows:** Select `Cyber v1 (nodecode-cyber-v1)` in a Dify Chatflow, Workflow LLM node, or Agent node. Set `max_tokens` to at least `512-4096` so reasoning tokens do not exhaust the completion budget before the final answer.
- **Reasoning Depth Control:** Adjust `reasoning_effort` (`low`, `medium`, `high`) per node depending on latency vs depth needs.
- **Strict JSON / Classifier Nodes:** Set `response_format` to `json_object` and set `include_thinking` to `false` so downstream JSON parsers receive clean JSON with no `<think>` prefix.
- **Long Multi-Turn Agent Loops:** Set `prompt_cache_key` to maximize `$0.009/M` cached input hits across repeated system prompts and tool definitions.

## License

MIT License - see [LICENSE](LICENSE).
