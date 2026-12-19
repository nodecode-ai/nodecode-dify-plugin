"""Unit tests for the Nodecode Dify model provider plugin."""

from __future__ import annotations

import json
import pathlib
import re
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest
import requests
from dify_plugin.entities.model.message import (
    AssistantPromptMessage,
    ImagePromptMessageContent,
    SystemPromptMessage,
    TextPromptMessageContent,
    ToolPromptMessage,
    UserPromptMessage,
    PromptMessageTool,
)
from dify_plugin.errors.model import (
    CredentialsValidateFailedError,
    InvokeAuthorizationError,
    InvokeBadRequestError,
    InvokeConnectionError,
    InvokeRateLimitError,
    InvokeServerUnavailableError,
)

from models.client import parse_config, post_chat_completions, validate_access
from models.llm.llm import (
    NodecodeLargeLanguageModel,
    format_non_stream_content,
    serialize_messages,
)
from models.metering import (
    compute_usage,
    enforce_budget_cap,
    estimate_input_cost_usd,
    extract_usage_counts,
)
from provider.nodecode import NodecodeModelProvider


class _FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        json_data: dict | None = None,
        lines: list[str] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._json_data = json_data
        self._lines = lines or []
        self.headers = headers or {}
        self.closed = False

    def json(self) -> dict:
        if self._json_data is None:
            raise ValueError("not json")
        return self._json_data

    def iter_lines(self, decode_unicode: bool = True):
        for line in self._lines:
            yield line if decode_unicode else line.encode("utf-8")

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# Configuration & credential validation
# ---------------------------------------------------------------------------
def test_parse_config_defaults_and_bounds():
    cfg = parse_config({"api_key": "  sk-nc-example  "})
    assert cfg.auth_value == "sk-nc-example"
    assert cfg.default_cache_key is None
    assert cfg.max_cost_usd is None
    assert cfg.timeout_secs == 180.0
    assert cfg.max_retries == 2


def test_parse_config_rejects_invalid_values():
    with pytest.raises(CredentialsValidateFailedError):
        parse_config({})
    with pytest.raises(CredentialsValidateFailedError):
        parse_config({"api_key": "sk-nc-1", "max_cost_per_request_usd": "-0.1"})
    with pytest.raises(CredentialsValidateFailedError):
        parse_config({"api_key": "sk-nc-1", "request_timeout": "5"})
    with pytest.raises(CredentialsValidateFailedError):
        parse_config({"api_key": "sk-nc-1", "max_retries": "9"})


def test_validate_access_success_and_missing_model():
    ok_resp = _FakeResponse(
        200,
        {"object": "list", "data": [{"id": "nodecode-cyber-v1"}]},
    )
    with patch("models.client.requests.get", return_value=ok_resp) as mock_get:
        validate_access({"api_key": "sk-nc-good"}, expected_model="nodecode-cyber-v1")
        assert mock_get.call_args.kwargs["timeout"] == (10.0, 30.0)
        assert ok_resp.closed

    missing_resp = _FakeResponse(200, {"object": "list", "data": [{"id": "other"}]})
    with patch("models.client.requests.get", return_value=missing_resp):
        with pytest.raises(CredentialsValidateFailedError):
            validate_access({"api_key": "sk-nc-good"}, expected_model="nodecode-cyber-v1")

    unauth_resp = _FakeResponse(401, {"error": {"message": "Invalid key"}})
    with patch("models.client.requests.get", return_value=unauth_resp):
        with pytest.raises(CredentialsValidateFailedError):
            NodecodeModelProvider(MagicMock(), MagicMock()).validate_provider_credentials({"api_key": "sk-nc-bad"})


# ---------------------------------------------------------------------------
# Metering & budget guardrails
# ---------------------------------------------------------------------------
def test_tiered_prompt_cache_metering_standard_and_long_context():
    # 1,000,000 input with 900,000 cached (> 262,144 => 4x cached rate = $0.036/M)
    usage_long = compute_usage(
        "nodecode-cyber-v1",
        input_count=1_000_000,
        output_count=10_000,
        cached_input_count=900_000,
        latency=1.25,
    )
    # uncached: 100k * 0.33/1M = 0.033; cached: 900k * 0.036/1M = 0.0324 => 0.0654
    assert usage_long.prompt_price == Decimal("0.0654000")
    assert usage_long.completion_price == Decimal("0.0132000")
    assert usage_long.total_price == Decimal("0.0786000")

    # Standard context <= 262,144: 100,000 input with 80,000 cached ($0.009/M)
    usage_std = compute_usage(
        "nodecode-cyber-v1",
        input_count=100_000,
        output_count=1_000,
        cached_input_count=80_000,
    )
    # uncached: 20k * 0.33/1M = 0.0066; cached: 80k * 0.009/1M = 0.00072 => 0.00732
    assert usage_std.prompt_price == Decimal("0.0073200")
    assert usage_std.completion_price == Decimal("0.0013200")
    assert usage_std.total_price == Decimal("0.0086400")


def test_budget_cap_blocks_oversized_prompt_preflight():
    assert estimate_input_cost_usd("nodecode-cyber-v1", 1_000_000) == Decimal("0.3300000")
    with pytest.raises(InvokeBadRequestError):
        enforce_budget_cap("nodecode-cyber-v1", 1_000_000, Decimal("0.20"))
    enforce_budget_cap("nodecode-cyber-v1", 100_000, Decimal("0.20"))


def test_extract_usage_counts():
    assert extract_usage_counts(
        {"prompt_tokens": 500, "completion_tokens": 80, "prompt_tokens_details": {"cached_tokens": 400}}
    ) == (500, 80, 400)
    assert extract_usage_counts(None) == (0, 0, 0)


# ---------------------------------------------------------------------------
# Retry & error mapping resilience
# ---------------------------------------------------------------------------
def test_retry_after_and_transient_recovery():
    cfg = parse_config({"api_key": "sk-nc-1", "max_retries": "2"})
    r429 = _FakeResponse(429, {"error": {"message": "slow down"}}, headers={"Retry-After": "0.01"})
    r200 = _FakeResponse(200, {"choices": []})
    with patch("models.client.requests.post", side_effect=[r429, r200]) as mock_post, patch(
        "models.client.time.sleep"
    ) as mock_sleep:
        resp = post_chat_completions(cfg, {"model": "nodecode-cyber-v1"}, stream=False)
        assert resp is r200
        assert r429.closed
        assert mock_post.call_count == 2
        mock_sleep.assert_called_once()


def test_error_mapping_classes():
    cfg = parse_config({"api_key": "sk-nc-1", "max_retries": "0"})
    for code, exc_cls in [
        (401, InvokeAuthorizationError),
        (429, InvokeRateLimitError),
        (400, InvokeBadRequestError),
        (503, InvokeServerUnavailableError),
    ]:
        resp = _FakeResponse(code, {"error": {"type": "err", "message": "boom"}})
        with patch("models.client.requests.post", return_value=resp):
            with pytest.raises(exc_cls):
                post_chat_completions(cfg, {}, stream=False)
            assert resp.closed

    with patch("models.client.requests.post", side_effect=requests.Timeout("timeout")):
        with pytest.raises(InvokeConnectionError):
            post_chat_completions(cfg, {}, stream=False)


# ---------------------------------------------------------------------------
# Message serialization, non-streaming, and streaming reasoning/tools/usage
# ---------------------------------------------------------------------------
def test_serialize_multimodal_and_tool_messages():
    msgs = [
        SystemPromptMessage(content="You are helpful."),
        UserPromptMessage(
            content=[
                TextPromptMessageContent(data="Inspect this image"),
                ImagePromptMessageContent(
                    format="png",
                    url="https://example.com/screen.png",
                    mime_type="image/png",
                ),
            ]
        ),
        AssistantPromptMessage(
            content="",
            tool_calls=[
                AssistantPromptMessage.ToolCall(
                    id="call_1",
                    type="function",
                    function=AssistantPromptMessage.ToolCall.ToolCallFunction(
                        name="scan_port",
                        arguments='{"port":22}',
                    ),
                )
            ],
        ),
        ToolPromptMessage(content='{"service":"ssh"}', tool_call_id="call_1", name="scan_port"),
    ]
    out = serialize_messages(msgs)
    assert out[0] == {"role": "system", "content": "You are helpful."}
    assert out[1]["content"][1]["type"] == "image_url"
    assert out[2]["content"] is None
    assert out[2]["tool_calls"][0]["function"]["name"] == "scan_port"
    assert out[3]["tool_call_id"] == "call_1"


def test_non_stream_reasoning_toggle_and_cached_usage():
    model = NodecodeLargeLanguageModel([])
    body = {
        "model": "nodecode-cyber-v1",
        "system_fingerprint": "fp-1",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "reasoning": "Checking port 22.",
                    "content": "SSH is open.",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 1000,
            "completion_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 800},
        },
    }

    with patch("models.llm.llm.post_chat_completions", return_value=_FakeResponse(200, body)) as mock_post:
        res = model._invoke(
            model="nodecode-cyber-v1",
            credentials={"api_key": "sk-nc-1", "default_prompt_cache_key": "agent-loop-1"},
            prompt_messages=[UserPromptMessage(content="Check 22/tcp")],
            model_parameters={"include_thinking": True, "reasoning_effort": "low"},
            stream=False,
        )
        assert "<think>\nChecking port 22.\n</think>SSH is open." == res.message.content
        assert res.usage.prompt_tokens == 1000
        # 200 uncached * 0.33/1M + 800 cached * 0.009/1M = 0.000066 + 0.0000072 = 0.0000732
        assert res.usage.prompt_price == Decimal("0.0000732")
        sent_payload = mock_post.call_args.args[1]
        assert sent_payload["prompt_cache_key"] == "agent-loop-1"
        assert sent_payload["reasoning_effort"] == "low"

    with patch("models.llm.llm.post_chat_completions", return_value=_FakeResponse(200, body)):
        res_stripped = model._invoke(
            model="nodecode-cyber-v1",
            credentials={"api_key": "sk-nc-1"},
            prompt_messages=[UserPromptMessage(content="Check 22/tcp")],
            model_parameters={"include_thinking": False},
            stream=False,
        )
        assert res_stripped.message.content == "SSH is open."


def test_stream_reasoning_tool_calls_and_final_usage():
    model = NodecodeLargeLanguageModel([])
    sse_lines = [
        "data: " + json.dumps({"model": "nodecode-cyber-v1", "choices": [{"delta": {"reasoning": "Step 1. "}}]}),
        "data: " + json.dumps({"model": "nodecode-cyber-v1", "choices": [{"delta": {"reasoning": "Step 2."}}]}),
        "data: " + json.dumps({"model": "nodecode-cyber-v1", "choices": [{"delta": {"content": "Answer."}}]}),
        "data: " + json.dumps({
            "model": "nodecode-cyber-v1",
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 200,
                "completion_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 100},
            },
        }),
        "data: [DONE]",
    ]
    fake_resp = _FakeResponse(200, lines=sse_lines)
    with patch("models.llm.llm.post_chat_completions", return_value=fake_resp):
        chunks = list(
            model._invoke(
                model="nodecode-cyber-v1",
                credentials={"api_key": "sk-nc-1"},
                prompt_messages=[UserPromptMessage(content="Hi")],
                model_parameters={"include_thinking": True},
                tools=[
                    PromptMessageTool(
                        name="ping",
                        description="Ping host",
                        parameters={"type": "object", "properties": {}},
                    )
                ],
                stream=True,
            )
        )
    assert fake_resp.closed
    combined = "".join(c.delta.message.content or "" for c in chunks)
    assert combined == "<think>\nStep 1. Step 2.\n</think>Answer."
    final = chunks[-1]
    assert final.delta.finish_reason == "stop"
    assert final.delta.usage is not None
    assert final.delta.usage.prompt_tokens == 200
    assert final.delta.usage.completion_tokens == 50
    # 100 uncached * 0.33/1M + 100 cached * 0.009/1M = 0.0000339
    assert final.delta.usage.prompt_price == Decimal("0.0000339")


def test_format_non_stream_content_edge_cases():
    assert format_non_stream_content("hi", "", include_thinking=True) == "hi"
    assert format_non_stream_content("", "thought", include_thinking=True) == "<think>\nthought\n</think>"
    assert format_non_stream_content("hi", "thought", include_thinking=False) == "hi"


CYBER_V1_CHECKPOINT = "1214"


def test_public_text_names_the_checkpoint_cyber_v1_serves():
    """The Marketplace shows README.md as the plugin's introduction, so every
    DeepSeek V4.1 Flash checkpoint the shipped text names must be the one
    Cyber v1 serves (the API quickstart at nodecode.ai/docs/cyber)."""
    root = pathlib.Path(__file__).resolve().parent.parent
    named: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if not path.is_file() or rel.parts[0] in {".git", "tests"}:
            continue
        if path.suffix not in {".md", ".yaml", ".yml", ".py", ".txt"}:
            continue
        for match in re.finditer(r"Flash (\d{4})", path.read_text(encoding="utf-8")):
            named.setdefault(match.group(1), []).append(str(rel))
    assert set(named) == {CYBER_V1_CHECKPOINT}, named
    assert "README.md" in named[CYBER_V1_CHECKPOINT]
