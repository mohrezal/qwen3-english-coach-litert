from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from typing import Any

from .prompts import GENERATION_SYSTEM_INSTRUCTION

logger = logging.getLogger(__name__)

GeneratorFn = Callable[[str], tuple[str, dict[str, int]]]


def empty_usage() -> dict[str, int]:
    return {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}


def merge_usage(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    keys = ("calls", "prompt_tokens", "completion_tokens", "reasoning_tokens")
    return {key: left.get(key, 0) + right.get(key, 0) for key in keys}


def summarize_error_body(body: str) -> str:
    text = (body or "").strip()
    if not text:
        return "empty body"

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return re.sub(r"\s+", " ", text)[:140]

    error = parsed.get("error") if isinstance(parsed, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    if isinstance(message, str) and message.strip():
        return re.sub(r"\s+", " ", message).strip()[:160]

    return re.sub(r"\s+", " ", text)[:140]


def parse_retry_after(header_value: str | None, fallback: float) -> float:
    if not header_value:
        return fallback

    try:
        return min(60.0, max(1.0, float(header_value)))
    except ValueError:
        return fallback


def parse_sse_stream(lines: Iterable[str | bytes]) -> tuple[str, dict[str, int]]:
    chunks: list[str] = []
    usage_data: dict[str, Any] = {}

    for raw_line in lines:
        line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else raw_line
        stripped = line.strip()
        if not stripped or not stripped.startswith("data:"):
            continue

        payload_text = stripped[5:].strip()
        if payload_text == "[DONE]":
            break

        try:
            event = json.loads(payload_text)
        except json.JSONDecodeError:
            continue

        if isinstance(event.get("usage"), dict):
            usage_data = event["usage"]

        for choice in event.get("choices") or []:
            piece = (choice.get("delta") or {}).get("content")
            if isinstance(piece, str):
                chunks.append(piece)

    details = usage_data.get("completion_tokens_details") or {}
    usage = {
        "calls": 1,
        "prompt_tokens": int(usage_data.get("prompt_tokens") or 0),
        "completion_tokens": int(usage_data.get("completion_tokens") or 0),
        "reasoning_tokens": int(details.get("reasoning_tokens") or usage_data.get("reasoning_tokens") or 0),
    }
    return "".join(chunks), usage


def read_http_error_body(error: urllib.error.HTTPError) -> str:
    try:
        return error.read().decode("utf-8", errors="replace")[:800]
    except OSError:
        return ""


def post_json_with_retry(
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    timeout_seconds: int = 120,
    max_retries: int = 4,
    expect_sse: bool = False,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str, Any]:
    encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request_headers = dict(headers)
    request_headers["Content-Type"] = "application/json"
    request_headers["Connection"] = "close"
    if expect_sse:
        request_headers["Accept"] = "text/event-stream, application/json"

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        request = urllib.request.Request(url, data=encoded, headers=request_headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                content_type = (response.headers.get("Content-Type") or "").lower()
                if expect_sse and "text/event-stream" in content_type:
                    return "sse", parse_sse_stream(response)
                return "json", json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            message = summarize_error_body(read_http_error_body(error))
            if error.code == 429:
                if attempt >= max_retries:
                    raise RuntimeError(f"HTTP 429 quota exhausted after {max_retries} retries: {message}") from error
                header = error.headers.get("Retry-After") if error.headers else None
                wait = parse_retry_after(header, min(60.0, 2.0 ** (attempt + 2)))
                logger.warning("Rate limit hit. status=429 retry_after=%.1fs attempt=%d/%d", wait, attempt + 1, max_retries)
                sleep_fn(wait)
                last_error = error
                continue

            if error.code in (500, 502, 503, 504):
                if attempt >= max_retries:
                    raise RuntimeError(f"HTTP {error.code} persisted after {max_retries} retries: {message}") from error
                wait = min(60.0, 2.0 ** (attempt + 1))
                logger.warning("Transient HTTP error. status=%d retry_after=%.1fs attempt=%d/%d", error.code, wait, attempt + 1, max_retries)
                sleep_fn(wait)
                last_error = error
                continue

            raise RuntimeError(f"HTTP {error.code}: {message}") from error
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
            if attempt >= max_retries:
                raise RuntimeError(f"Network error persisted after {max_retries} retries: {error}") from error
            wait = min(60.0, 2.0 ** (attempt + 1))
            logger.warning("Network error. retry_after=%.1fs attempt=%d/%d error=%s", wait, attempt + 1, max_retries, error)
            sleep_fn(wait)
            last_error = error

    raise RuntimeError(f"Request failed: {last_error}")


def generate_with_gemini(
    prompt: str,
    api_key: str,
    model: str = "gemini-2.5-flash",
    base_url: str = "https://generativelanguage.googleapis.com/v1beta",
    timeout_seconds: int = 120,
    max_retries: int = 4,
    temperature: float = 0.7,
    system_prompt: str = GENERATION_SYSTEM_INSTRUCTION,
) -> tuple[str, dict[str, int]]:
    url = f"{base_url.rstrip('/')}/models/{model}:generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature},
    }
    _, payload = post_json_with_retry(
        url,
        {"x-goog-api-key": api_key},
        body,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        expect_sse=False,
    )

    candidates = payload.get("candidates") or []
    parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
    text = "".join(str(part.get("text", "")) for part in parts if isinstance(part, dict))
    meta = payload.get("usageMetadata") or {}
    usage = {
        "calls": 1,
        "prompt_tokens": int(meta.get("promptTokenCount") or 0),
        "completion_tokens": int(meta.get("candidatesTokenCount") or 0),
        "reasoning_tokens": int(meta.get("thoughtsTokenCount") or 0),
    }
    return text, usage


def generate_with_openai(
    prompt: str,
    api_key: str,
    model: str = "deepseek/deepseek-chat",
    base_url: str = "https://openrouter.ai/api/v1",
    timeout_seconds: int = 120,
    max_retries: int = 4,
    temperature: float = 0.7,
    stream: bool = True,
    system_prompt: str = GENERATION_SYSTEM_INSTRUCTION,
) -> tuple[str, dict[str, int]]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
    }
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}

    mode, payload = post_json_with_retry(
        url,
        {"Authorization": f"Bearer {api_key}"},
        body,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        expect_sse=stream,
    )
    if mode == "sse":
        return payload

    choices = payload.get("choices") or []
    text = str((choices[0].get("message") or {}).get("content", "")) if choices else ""
    usage_data = payload.get("usage") or {}
    details = usage_data.get("completion_tokens_details") or {}
    usage = {
        "calls": 1,
        "prompt_tokens": int(usage_data.get("prompt_tokens") or 0),
        "completion_tokens": int(usage_data.get("completion_tokens") or 0),
        "reasoning_tokens": int(details.get("reasoning_tokens") or usage_data.get("reasoning_tokens") or 0),
    }
    return text, usage


def create_generator(
    provider: str = "gemini",
    model: str = "gemini-2.5-flash",
    base_url: str | None = None,
    api_key_env: str | None = None,
    api_key: str | None = None,
    timeout_seconds: int = 120,
    max_retries: int = 4,
    temperature: float = 0.7,
    stream: bool = True,
) -> GeneratorFn:
    env_name = api_key_env or ("GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY")
    key = (api_key if api_key is not None else os.environ.get(env_name, "")).strip()
    if not key:
        raise ValueError(f"Missing environment variable {env_name}. Export it before running curate.")

    if provider == "gemini":
        url = base_url or "https://generativelanguage.googleapis.com/v1beta"
        return lambda prompt: generate_with_gemini(
            prompt,
            api_key=key,
            model=model,
            base_url=url,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            temperature=temperature,
        )

    if provider in ("openai", "openrouter", "openai-compatible"):
        url = base_url or "https://openrouter.ai/api/v1"
        return lambda prompt: generate_with_openai(
            prompt,
            api_key=key,
            model=model,
            base_url=url,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            temperature=temperature,
            stream=stream,
        )

    raise ValueError(f"Unsupported provider {provider!r}")
