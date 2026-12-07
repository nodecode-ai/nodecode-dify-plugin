"""Resilient, fixed-endpoint HTTPS client for the Nodecode API."""

from __future__ import annotations

import random
import time
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from http import HTTPStatus
from typing import Any

import requests
from dify_plugin.errors.model import (
    CredentialsValidateFailedError,
    InvokeAuthorizationError,
    InvokeBadRequestError,
    InvokeConnectionError,
    InvokeRateLimitError,
    InvokeServerUnavailableError,
)

API_BASE_URL = "https://api.nodecode.ai/v1"
MODELS_URL = f"{API_BASE_URL}/models"
CHAT_COMPLETIONS_URL = f"{API_BASE_URL}/chat/completions"

DEFAULT_TIMEOUT_SECS = 180.0
MIN_TIMEOUT_SECS = 10.0
MAX_TIMEOUT_SECS = 600.0
CONNECT_TIMEOUT_SECS = 10.0
VALIDATION_TIMEOUT = (10.0, 30.0)

DEFAULT_MAX_RETRIES = 2
MIN_RETRIES = 0
MAX_RETRIES = 5
MAX_RETRY_DELAY_SECS = 30.0
BASE_BACKOFF_SECS = 0.5
MAX_BACKOFF_SECS = 8.0

RETRYABLE_STATUS_CODES = {
    HTTPStatus.TOO_MANY_REQUESTS,
    HTTPStatus.BAD_GATEWAY,
    HTTPStatus.SERVICE_UNAVAILABLE,
    HTTPStatus.GATEWAY_TIMEOUT,
}


@dataclass(frozen=True)
class ClientConfig:
    auth_value: str
    default_cache_key: str | None
    max_cost_usd: Decimal | None
    timeout_secs: float
    max_retries: int


def parse_config(raw: Mapping[str, Any]) -> ClientConfig:
    """Parse and strictly validate provider configuration fields."""
    raw_key = raw.get("api_key")
    if not isinstance(raw_key, str) or not raw_key.strip():
        raise CredentialsValidateFailedError("Nodecode API key is required.")
    cleaned_key = raw_key.strip()

    raw_cache = raw.get("default_prompt_cache_key")
    cache_key = raw_cache.strip() if isinstance(raw_cache, str) and raw_cache.strip() else None

    max_cost: Decimal | None = None
    raw_cap = raw.get("max_cost_per_request_usd")
    if raw_cap is not None and str(raw_cap).strip() != "":
        try:
            parsed_cap = Decimal(str(raw_cap).strip())
        except InvalidOperation as ex:
            raise CredentialsValidateFailedError(
                "max_cost_per_request_usd must be a non-negative decimal number."
            ) from ex
        if parsed_cap.is_nan() or parsed_cap.is_infinite() or parsed_cap < 0:
            raise CredentialsValidateFailedError(
                "max_cost_per_request_usd must be a non-negative decimal number."
            )
        max_cost = parsed_cap

    timeout_secs = DEFAULT_TIMEOUT_SECS
    raw_timeout = raw.get("request_timeout")
    if raw_timeout is not None and str(raw_timeout).strip() != "":
        try:
            timeout_secs = float(str(raw_timeout).strip())
        except ValueError as ex:
            raise CredentialsValidateFailedError(
                "request_timeout must be a number between 10 and 600 seconds."
            ) from ex
        if not (MIN_TIMEOUT_SECS <= timeout_secs <= MAX_TIMEOUT_SECS):
            raise CredentialsValidateFailedError(
                "request_timeout must be between 10 and 600 seconds."
            )

    max_retries = DEFAULT_MAX_RETRIES
    raw_retries = raw.get("max_retries")
    if raw_retries is not None and str(raw_retries).strip() != "":
        try:
            max_retries = int(str(raw_retries).strip())
        except ValueError as ex:
            raise CredentialsValidateFailedError(
                "max_retries must be an integer between 0 and 5."
            ) from ex
        if not (MIN_RETRIES <= max_retries <= MAX_RETRIES):
            raise CredentialsValidateFailedError(
                "max_retries must be an integer between 0 and 5."
            )

    cfg = ClientConfig(
        auth_value=cleaned_key,
        default_cache_key=cache_key,
        max_cost_usd=max_cost,
        timeout_secs=timeout_secs,
        max_retries=max_retries,
    )
    return cfg


def _build_headers(cfg: ClientConfig) -> dict[str, str]:
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cfg.auth_value}",
        "User-Agent": "nodecode-dify-plugin/0.1.0",
    }
    return headers


def _extract_safe_error_detail(response: requests.Response) -> str:
    """Return a concise, sanitized API error summary without leaking payloads."""
    try:
        body = response.json()
    except ValueError:
        return f"HTTP {response.status_code}"
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            err_type = str(err.get("type") or "").strip()
            err_code = str(err.get("code") or "").strip()
            err_msg = str(err.get("message") or "").strip()
            parts = [p for p in (err_type, err_code, err_msg) if p]
            if parts:
                return f"HTTP {response.status_code}: " + " - ".join(parts)[:240]
        elif isinstance(err, str) and err.strip():
            return f"HTTP {response.status_code}: {err.strip()[:240]}"
    return f"HTTP {response.status_code}"


def _retry_delay_secs(attempt: int, response: requests.Response | None) -> float:
    if response is not None:
        header_val = response.headers.get("Retry-After")
        if header_val:
            try:
                parsed = float(header_val.strip())
                if parsed > 0:
                    return min(parsed, MAX_RETRY_DELAY_SECS)
            except ValueError:
                pass
    exp_delay = min(BASE_BACKOFF_SECS * (2**attempt), MAX_BACKOFF_SECS)
    jitter = random.uniform(0.0, exp_delay * 0.25)
    return min(exp_delay + jitter, MAX_RETRY_DELAY_SECS)


def raise_for_api_error(response: requests.Response) -> None:
    """Translate a non-200 Nodecode HTTP response into a Dify model error."""
    status = response.status_code
    detail = _extract_safe_error_detail(response)
    if status in {HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN}:
        raise InvokeAuthorizationError(f"Nodecode authentication failed ({detail}).")
    if status == HTTPStatus.TOO_MANY_REQUESTS:
        raise InvokeRateLimitError(f"Nodecode rate limit exceeded ({detail}).")
    if status in {
        HTTPStatus.BAD_REQUEST,
        HTTPStatus.NOT_FOUND,
        HTTPStatus.UNPROCESSABLE_ENTITY,
    }:
        raise InvokeBadRequestError(f"Nodecode rejected the request ({detail}).")
    if status >= 500:
        raise InvokeServerUnavailableError(f"Nodecode service error ({detail}).")
    raise InvokeBadRequestError(f"Nodecode request failed ({detail}).")


def validate_access(raw_settings: Mapping[str, Any], expected_model: str | None = None) -> None:
    """Verify Nodecode API access and optional model availability via GET /v1/models."""
    cfg = parse_config(raw_settings)
    try:
        response = requests.get(
            "https://api.nodecode.ai/v1/models",
            headers=_build_headers(cfg),
            timeout=VALIDATION_TIMEOUT,
        )
    except requests.RequestException as ex:
        raise CredentialsValidateFailedError(
            "Unable to reach api.nodecode.ai during validation."
        ) from ex

    try:
        if response.status_code in {HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN}:
            raise CredentialsValidateFailedError("Invalid Nodecode API key.")
        if response.status_code != HTTPStatus.OK:
            detail = _extract_safe_error_detail(response)
            raise CredentialsValidateFailedError(
                f"Nodecode validation failed ({detail})."
            )
        try:
            payload = response.json()
        except ValueError as ex:
            raise CredentialsValidateFailedError(
                "Nodecode returned an unexpected response during validation."
            ) from ex
    finally:
        response.close()

    items = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise CredentialsValidateFailedError(
            "Nodecode returned an unexpected model catalog."
        )

    if expected_model is not None:
        available = {
            item.get("id") for item in items if isinstance(item, dict) and item.get("id")
        }
        if expected_model not in available:
            raise CredentialsValidateFailedError(
                f"Model '{expected_model}' is not available on this Nodecode account."
            )


def post_chat_completions(
    cfg: ClientConfig,
    payload: dict[str, Any],
    *,
    stream: bool,
) -> requests.Response:
    """POST /v1/chat/completions with Retry-After and exponential backoff resilience."""
    headers = _build_headers(cfg)
    req_timeout = (CONNECT_TIMEOUT_SECS, cfg.timeout_secs)
    total_attempts = cfg.max_retries + 1

    for attempt in range(total_attempts):
        response: requests.Response | None = None
        try:
            response = requests.post(
                "https://api.nodecode.ai/v1/chat/completions",
                headers=headers,
                json=payload,
                stream=stream,
                timeout=req_timeout,
            )
        except (requests.ConnectionError, requests.Timeout) as ex:
            if attempt + 1 < total_attempts:
                time.sleep(_retry_delay_secs(attempt, None))
                continue
            raise InvokeConnectionError(
                "Connection to api.nodecode.ai timed out or failed after retries."
            ) from ex
        except requests.RequestException as ex:
            raise InvokeConnectionError(
                "Network error while calling api.nodecode.ai."
            ) from ex

        if response.status_code == HTTPStatus.OK:
            return response

        if response.status_code in RETRYABLE_STATUS_CODES and attempt + 1 < total_attempts:
            delay = _retry_delay_secs(attempt, response)
            response.close()
            time.sleep(delay)
            continue

        try:
            raise_for_api_error(response)
        finally:
            response.close()

    raise InvokeServerUnavailableError("Nodecode request failed after exhausting retries.")
