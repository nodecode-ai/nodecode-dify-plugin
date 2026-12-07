"""First-party Dify LargeLanguageModel implementation for Nodecode Cyber v1."""

from __future__ import annotations

import json
import time
from collections.abc import Generator, Mapping
from typing import Any

import requests
from dify_plugin import LargeLanguageModel
from dify_plugin.entities.model.llm import (
    LLMResult,
    LLMResultChunk,
    LLMResultChunkDelta,
    LLMUsage,
)
from dify_plugin.entities.model.message import (
    AssistantPromptMessage,
    ImagePromptMessageContent,
    PromptMessage,
    PromptMessageContentType,
    PromptMessageRole,
    PromptMessageTool,
    TextPromptMessageContent,
    ToolPromptMessage,
)
from dify_plugin.errors.model import (
    InvokeBadRequestError,
    InvokeConnectionError,
    InvokeError,
)

from models.client import parse_config, post_chat_completions, validate_access
from models.metering import (
    compute_usage,
    enforce_budget_cap,
    extract_usage_counts,
)


def _serialize_content_part(part: Any) -> dict[str, Any] | None:
    if isinstance(part, TextPromptMessageContent) or getattr(part, "type", None) == PromptMessageContentType.TEXT:
        return {"type": "text", "text": part.data}
    if isinstance(part, ImagePromptMessageContent) or getattr(part, "type", None) == PromptMessageContentType.IMAGE:
        image_url = part.url or part.base64_data
        if not image_url:
            return None
        payload: dict[str, Any] = {"url": image_url}
        detail = getattr(part, "detail", None)
        if detail is not None:
            payload["detail"] = detail.value if hasattr(detail, "value") else str(detail)
        return {"type": "image_url", "image_url": payload}
    return None


def serialize_messages(prompt_messages: list[PromptMessage]) -> list[dict[str, Any]]:
    """Convert Dify PromptMessage objects to Nodecode chat completion messages."""
    serialized: list[dict[str, Any]] = []
    for msg in prompt_messages:
        role = msg.role.value if hasattr(msg.role, "value") else str(msg.role)
        if role == PromptMessageRole.DEVELOPER.value:
            role = PromptMessageRole.SYSTEM.value

        entry: dict[str, Any] = {"role": role}
        content = msg.content
        if isinstance(content, list):
            parts = [_serialize_content_part(p) for p in content]
            cleaned = [p for p in parts if p is not None]
            entry["content"] = cleaned if cleaned else ""
        elif content is None:
            entry["content"] = ""
        else:
            entry["content"] = str(content)

        if isinstance(msg, AssistantPromptMessage) and msg.tool_calls:
            entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type or "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
            if entry["content"] == "":
                entry["content"] = None

        if isinstance(msg, ToolPromptMessage):
            entry["tool_call_id"] = msg.tool_call_id
            if msg.name:
                entry["name"] = msg.name

        serialized.append(entry)
    return serialized


def serialize_tools(tools: list[PromptMessageTool] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    result = [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }
        for tool in tools
    ]
    return result


def format_non_stream_content(
    content: str,
    reasoning: str,
    *,
    include_thinking: bool,
) -> str:
    if include_thinking and reasoning:
        if content:
            return f"<think>\n{reasoning}\n</think>{content}"
        return f"<think>\n{reasoning}\n</think>"
    return content


def parse_tool_calls(raw_calls: Any) -> list[AssistantPromptMessage.ToolCall]:
    parsed: list[AssistantPromptMessage.ToolCall] = []
    if not isinstance(raw_calls, list):
        return parsed
    for item in raw_calls:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") or {}
        if not isinstance(fn, dict):
            fn = {}
        parsed.append(
            AssistantPromptMessage.ToolCall(
                id=str(item.get("id") or ""),
                type=str(item.get("type") or "function"),
                function=AssistantPromptMessage.ToolCall.ToolCallFunction(
                    name=str(fn.get("name") or ""),
                    arguments=str(fn.get("arguments") or ""),
                ),
            )
        )
    return parsed


class NodecodeLargeLanguageModel(LargeLanguageModel):
    @property
    def _invoke_error_mapping(self) -> dict[type[InvokeError], list[type[Exception]]]:
        return {
            InvokeConnectionError: [requests.RequestException],
        }

    def validate_credentials(self, model: str, credentials: Mapping[str, Any]) -> None:
        validate_access(credentials, expected_model=model)

    def get_num_tokens(
        self,
        model: str,
        credentials: dict,
        prompt_messages: list[PromptMessage],
        tools: list[PromptMessageTool] | None = None,
    ) -> int:
        parts: list[str] = []
        for msg in prompt_messages:
            if isinstance(msg.content, str):
                parts.append(msg.content)
            elif isinstance(msg.content, list):
                for item in msg.content:
                    if isinstance(item, TextPromptMessageContent):
                        parts.append(item.data)
            if isinstance(msg, AssistantPromptMessage) and msg.tool_calls:
                for tc in msg.tool_calls:
                    parts.append(tc.function.name)
                    parts.append(tc.function.arguments)
        if tools:
            for tool in tools:
                parts.append(tool.name)
                parts.append(tool.description or "")
                parts.append(json.dumps(tool.parameters or {}, separators=(",", ":")))

        joined = "\n".join(parts)
        if not joined:
            return 0
        try:
            count = self._get_num_tokens_by_gpt2(joined)
        except Exception:
            count = max(1, len(joined) // 4)
        # Small per-message framing overhead
        total = int(count) + len(prompt_messages) * 4
        return total

    def _build_request_payload(
        self,
        model: str,
        prompt_messages: list[PromptMessage],
        model_parameters: dict[str, Any],
        tools: list[PromptMessageTool] | None,
        stop: list[str] | None,
        stream: bool,
        user: str | None,
        default_cache_key: str | None,
    ) -> tuple[dict[str, Any], bool]:
        params = dict(model_parameters or {})
        include_thinking = bool(params.pop("include_thinking", True))
        node_cache_key = params.pop("prompt_cache_key", None)
        resolved_cache_key = (
            node_cache_key.strip()
            if isinstance(node_cache_key, str) and node_cache_key.strip()
            else default_cache_key
        )

        payload: dict[str, Any] = {
            "model": model,
            "messages": serialize_messages(prompt_messages),
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}

        for numeric_key in ("temperature", "top_p", "max_tokens", "presence_penalty", "frequency_penalty"):
            val = params.get(numeric_key)
            if val is not None:
                payload[numeric_key] = val

        effort = params.get("reasoning_effort")
        if isinstance(effort, str) and effort.strip() in {"low", "medium", "high"}:
            payload["reasoning_effort"] = effort.strip()

        resp_fmt = params.get("response_format")
        if isinstance(resp_fmt, str) and resp_fmt in {"text", "json_object"}:
            payload["response_format"] = {"type": resp_fmt}
        elif isinstance(resp_fmt, dict):
            payload["response_format"] = resp_fmt

        if resolved_cache_key:
            payload["prompt_cache_key"] = resolved_cache_key

        serialized_tools = serialize_tools(tools)
        if serialized_tools:
            payload["tools"] = serialized_tools
            payload["tool_choice"] = "auto"

        if stop:
            payload["stop"] = stop

        if user:
            payload["user"] = user

        return payload, include_thinking

    def _invoke(
        self,
        model: str,
        credentials: dict,
        prompt_messages: list[PromptMessage],
        model_parameters: dict,
        tools: list[PromptMessageTool] | None = None,
        stop: list[str] | None = None,
        stream: bool = True,
        user: str | None = None,
    ) -> LLMResult | Generator[LLMResultChunk, None, None]:
        cfg = parse_config(credentials)
        estimated_in = self.get_num_tokens(model, credentials, prompt_messages, tools)
        enforce_budget_cap(model, estimated_in, cfg.max_cost_usd)

        payload, include_thinking = self._build_request_payload(
            model=model,
            prompt_messages=prompt_messages,
            model_parameters=model_parameters,
            tools=tools,
            stop=stop,
            stream=stream,
            user=user,
            default_cache_key=cfg.default_cache_key,
        )

        started = time.perf_counter()
        response = post_chat_completions(cfg, payload, stream=stream)

        if stream:
            return self._stream_response(
                model=model,
                prompt_messages=prompt_messages,
                response=response,
                include_thinking=include_thinking,
                started=started,
                fallback_in_count=estimated_in,
            )

        try:
            return self._parse_blocking_response(
                model=model,
                prompt_messages=prompt_messages,
                response=response,
                include_thinking=include_thinking,
                started=started,
                fallback_in_count=estimated_in,
            )
        finally:
            response.close()

    def _parse_blocking_response(
        self,
        *,
        model: str,
        prompt_messages: list[PromptMessage],
        response: requests.Response,
        include_thinking: bool,
        started: float,
        fallback_in_count: int,
    ) -> LLMResult:
        try:
            body = response.json()
        except ValueError as ex:
            raise InvokeBadRequestError("Nodecode returned invalid JSON.") from ex

        choices = body.get("choices") or []
        first = choices[0] if choices and isinstance(choices[0], dict) else {}
        raw_msg = first.get("message") if isinstance(first.get("message"), dict) else {}

        raw_content = raw_msg.get("content") or ""
        raw_reasoning = raw_msg.get("reasoning") or raw_msg.get("reasoning_content") or ""
        final_text = format_non_stream_content(
            str(raw_content),
            str(raw_reasoning),
            include_thinking=include_thinking,
        )
        tool_calls = parse_tool_calls(raw_msg.get("tool_calls"))

        in_count, out_count, cached_count = extract_usage_counts(body.get("usage"))
        if in_count == 0:
            in_count = fallback_in_count
        latency = time.perf_counter() - started
        usage = compute_usage(model, in_count, out_count, cached_count, latency)

        assistant_msg = AssistantPromptMessage(
            content=final_text,
            tool_calls=tool_calls,
        )
        result = LLMResult(
            model=str(body.get("model") or model),
            prompt_messages=prompt_messages,
            message=assistant_msg,
            usage=usage,
            system_fingerprint=body.get("system_fingerprint"),
        )
        return result

    def _stream_response(
        self,
        *,
        model: str,
        prompt_messages: list[PromptMessage],
        response: requests.Response,
        include_thinking: bool,
        started: float,
        fallback_in_count: int,
    ) -> Generator[LLMResultChunk, None, None]:
        is_reasoning = False
        system_fingerprint: str | None = None
        response_model = model
        finish_reason: str | None = None
        raw_usage: dict[str, Any] | None = None
        accumulated_out_chars = 0
        chunk_index = 0

        try:
            for raw_line in response.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                try:
                    event = json.loads(data_str)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue

                if event.get("model"):
                    response_model = str(event["model"])
                if event.get("system_fingerprint"):
                    system_fingerprint = str(event["system_fingerprint"])
                if isinstance(event.get("usage"), dict):
                    raw_usage = event["usage"]

                choices = event.get("choices") or []
                if not choices or not isinstance(choices[0], dict):
                    continue
                choice = choices[0]
                if choice.get("finish_reason") is not None:
                    finish_reason = str(choice["finish_reason"])

                delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                delta_text = str(delta.get("content") or "")
                delta_reasoning = str(delta.get("reasoning") or delta.get("reasoning_content") or "")
                delta_tool_calls = parse_tool_calls(delta.get("tool_calls"))

                emitted_text = ""
                if include_thinking:
                    if delta_reasoning:
                        if not is_reasoning:
                            emitted_text = "<think>\n" + delta_reasoning
                            is_reasoning = True
                        else:
                            emitted_text = delta_reasoning
                        if delta_text or delta_tool_calls:
                            emitted_text += "\n</think>" + delta_text
                            is_reasoning = False
                    elif is_reasoning and (delta_text or delta_tool_calls):
                        emitted_text = "\n</think>" + delta_text
                        is_reasoning = False
                    else:
                        emitted_text = delta_text
                else:
                    emitted_text = delta_text

                if emitted_text or delta_tool_calls:
                    accumulated_out_chars += len(emitted_text)
                    chunk = LLMResultChunk(
                        model=response_model,
                        prompt_messages=prompt_messages,
                        system_fingerprint=system_fingerprint,
                        delta=LLMResultChunkDelta(
                            index=chunk_index,
                            message=AssistantPromptMessage(
                                content=emitted_text,
                                tool_calls=delta_tool_calls,
                            ),
                            usage=None,
                            finish_reason=None,
                        ),
                    )
                    chunk_index += 1
                    yield chunk

            # Close any dangling reasoning tag before final usage chunk
            closing_text = "\n</think>" if is_reasoning else ""
            in_count, out_count, cached_count = extract_usage_counts(raw_usage)
            if in_count == 0:
                in_count = fallback_in_count
            if out_count == 0 and accumulated_out_chars > 0:
                out_count = max(1, accumulated_out_chars // 4)
            latency = time.perf_counter() - started
            final_usage: LLMUsage = compute_usage(
                model,
                in_count,
                out_count,
                cached_count,
                latency,
            )

            final_chunk = LLMResultChunk(
                model=response_model,
                prompt_messages=prompt_messages,
                system_fingerprint=system_fingerprint,
                delta=LLMResultChunkDelta(
                    index=chunk_index,
                    message=AssistantPromptMessage(content=closing_text),
                    usage=final_usage,
                    finish_reason=finish_reason or "stop",
                ),
            )
            yield final_chunk
        finally:
            response.close()
