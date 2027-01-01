from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from .io import read_jsonl, write_jsonl_atomic
from .prompts import (
    GENERATION_SYSTEM_INSTRUCTION,
    TASK_COURSE_GEN,
    TASK_FREE_SPEAK_EVAL,
    TASK_PHRASE_COACH,
    build_chat_row,
    build_course_prompt,
    build_generation_prompt,
    build_phrase_prompt,
    build_rubric_prompt,
)
from .validator import count_words, extract_course_sentences, validate_row

logger = logging.getLogger(__name__)

CODE_FENCE_PATTERN = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$", re.DOTALL | re.IGNORECASE)
THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
BAND_DECIMAL_PATTERN = re.compile(r"^(GRA_BAND|LR_BAND):\s*([4-9])(?:\.\d+)?\s*$", re.MULTILINE)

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
        line = (
            raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else raw_line
        )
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
        "reasoning_tokens": int(
            details.get("reasoning_tokens") or usage_data.get("reasoning_tokens") or 0
        ),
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
                    raise RuntimeError(
                        f"HTTP 429 quota exhausted after {max_retries} retries: {message}"
                    ) from error
                header = error.headers.get("Retry-After") if error.headers else None
                wait = parse_retry_after(header, min(60.0, 2.0 ** (attempt + 2)))
                logger.warning(
                    "Rate limit hit. status=429 retry_after=%.1fs attempt=%d/%d",
                    wait,
                    attempt + 1,
                    max_retries,
                )
                sleep_fn(wait)
                last_error = error
                continue

            if error.code in (500, 502, 503, 504):
                if attempt >= max_retries:
                    raise RuntimeError(
                        f"HTTP {error.code} persisted after {max_retries} retries: {message}"
                    ) from error
                wait = min(60.0, 2.0 ** (attempt + 1))
                logger.warning(
                    "Transient HTTP error. status=%d retry_after=%.1fs attempt=%d/%d",
                    error.code,
                    wait,
                    attempt + 1,
                    max_retries,
                )
                sleep_fn(wait)
                last_error = error
                continue

            raise RuntimeError(f"HTTP {error.code}: {message}") from error
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as error:
            if attempt >= max_retries:
                raise RuntimeError(
                    f"Network error persisted after {max_retries} retries: {error}"
                ) from error
            wait = min(60.0, 2.0 ** (attempt + 1))
            logger.warning(
                "Network error. retry_after=%.1fs attempt=%d/%d error=%s",
                wait,
                attempt + 1,
                max_retries,
                error,
            )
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
        "reasoning_tokens": int(
            details.get("reasoning_tokens") or usage_data.get("reasoning_tokens") or 0
        ),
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
        raise ValueError(
            f"Missing environment variable {env_name}. Export it before running curate."
        )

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


def strip_response_wrappers(text: str) -> str:
    cleaned = THINK_PATTERN.sub("", text or "").strip()
    match = CODE_FENCE_PATTERN.match(cleaned)
    return match.group(1).strip() if match else cleaned


def parse_json_array(text: str) -> list[dict[str, Any]]:
    data = json.loads(strip_response_wrappers(text))
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        return [item for item in data["items"] if isinstance(item, dict)]
    if isinstance(data, dict) and "id" in data:
        return [data]

    raise ValueError("Expected JSON array of objects from provider.")


def normalize_band_integers(text: str) -> str:
    return BAND_DECIMAL_PATTERN.sub(
        lambda match: f"{match.group(1)}: {max(4, min(9, int(match.group(2))))}",
        text,
    )


def payload_to_chat_row(
    blueprint: dict[str, Any],
    payload: dict[str, Any],
    enable_thinking: bool = False,
) -> tuple[dict[str, Any] | None, list[str]]:
    row_id = str(blueprint["id"])
    task = str(blueprint["task"])
    errors: list[str] = []

    if not isinstance(payload, dict):
        return None, [f"{row_id}: payload must be a JSON object"]

    if payload.get("id") is not None and str(payload.get("id")) != row_id:
        errors.append(f"{row_id}: payload id mismatch ({payload.get('id')!r})")

    assistant = payload.get("assistantOutput")
    if not isinstance(assistant, str) or not assistant.strip():
        errors.append(f"{row_id}: missing non-empty string 'assistantOutput'")
        return None, errors
    assistant = assistant.strip()

    if task == TASK_COURSE_GEN:
        user = build_course_prompt(
            blueprint["decks"], blueprint["terms"], enable_thinking=enable_thinking
        )
        meta = {
            "level": blueprint["level"],
            "setting": blueprint["setting"],
            "tone": blueprint["tone"],
        }
        return build_chat_row(row_id, task, user, assistant, meta=meta), errors

    if task == TASK_FREE_SPEAK_EVAL:
        transcript = payload.get("transcript")
        if not isinstance(transcript, str) or not transcript.strip():
            errors.append(f"{row_id}: missing non-empty string 'transcript'")
            return None, errors

        clean_transcript = re.sub(r"\s+", " ", transcript).strip()
        measured_words = count_words(clean_transcript)
        reported_words = payload.get("wordCount")
        word_count = (
            reported_words
            if isinstance(reported_words, int) and abs(reported_words - measured_words) <= 5
            else measured_words
        )
        fillers = payload.get("fillerCount")
        pauses = payload.get("pauseCount")
        filler_count = fillers if isinstance(fillers, int) and fillers >= 0 else 0
        pause_count = pauses if isinstance(pauses, int) and pauses >= 0 else 0

        user = build_rubric_prompt(
            topic_title=blueprint["topicTitle"],
            question=blueprint["question"],
            transcript=clean_transcript,
            word_count=word_count,
            filler_count=filler_count,
            pause_count=pause_count,
        )
        meta = {"targetBand": blueprint["targetBand"], "topicTitle": blueprint["topicTitle"]}
        return build_chat_row(
            row_id, task, user, normalize_band_integers(assistant), meta=meta
        ), errors

    if task == TASK_PHRASE_COACH:
        partner = payload.get("partnerSetup")
        learner = payload.get("learnerSaid")
        if not isinstance(partner, str) or not partner.strip():
            errors.append(f"{row_id}: missing non-empty string 'partnerSetup'")
        if not isinstance(learner, str) or not learner.strip():
            errors.append(f"{row_id}: missing non-empty string 'learnerSaid'")
        if errors:
            return None, errors

        user = build_phrase_prompt(
            blueprint["targetTerm"],
            re.sub(r"\s+", " ", partner).strip(),
            re.sub(r"\s+", " ", learner).strip(),
        )
        meta = {"targetTerm": blueprint["targetTerm"], "caseType": blueprint["caseType"]}
        return build_chat_row(row_id, task, user, assistant, meta=meta), errors

    errors.append(f"{row_id}: unknown task {task!r}")
    return None, errors


def build_chunk_prompt(
    shard_id: str,
    task: str,
    blueprints: list[dict[str, Any]],
    prior_errors: dict[str, list[str]],
) -> str:
    sections = [
        f"SHARD: {shard_id} | TASK: {task} | ITEMS: {len(blueprints)}",
        'Return ONLY ONE raw valid JSON array containing exactly one object per item below, preserving each exact "id".',
        "No markdown fences, no commentary outside the JSON array.",
        "",
    ]

    for index, blueprint in enumerate(blueprints, start=1):
        row_id = str(blueprint["id"])
        sections.append(f"=== ITEM {index}/{len(blueprints)}: {row_id} ===")
        sections.append(build_generation_prompt(blueprint))
        errors = prior_errors.get(row_id)
        if errors:
            sections.append("FIX THESE PREVIOUS VALIDATION ERROR(S) FOR THIS ITEM:")
            for error in errors:
                sections.append(f"  - {error}")
        sections.append("")

    return "\n".join(sections)


def collect_existing_sentences(output_dir: Path, exclude_shard_id: str) -> set[str]:
    if not output_dir.exists():
        return set()

    excluded = f"{exclude_shard_id}.jsonl"
    seen: set[str] = set()
    for path in sorted(output_dir.glob("*.jsonl")):
        if path.name == excluded:
            continue
        for row in read_jsonl(path):
            seen.update(extract_course_sentences(row))

    return seen


def run_chunk(
    generator_fn: GeneratorFn,
    shard_id: str,
    task: str,
    chunk: list[dict[str, Any]],
    prior_errors: dict[str, list[str]],
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    prompt = build_chunk_prompt(shard_id, task, chunk, prior_errors)
    raw_text, usage = generator_fn(prompt)
    items = parse_json_array(raw_text)
    mapped = {
        item["id"].strip(): item
        for item in items
        if isinstance(item.get("id"), str) and item["id"].strip()
    }
    return mapped, usage


def fetch_chunks(
    generator_fn: GeneratorFn,
    shard_id: str,
    chunks: list[tuple[str, list[dict[str, Any]]]],
    prior_errors: dict[str, list[str]],
    max_workers: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    payloads: dict[str, dict[str, Any]] = {}
    usage = empty_usage()

    if max_workers <= 1 or len(chunks) <= 1:
        for task, chunk in chunks:
            try:
                mapped, chunk_usage = run_chunk(generator_fn, shard_id, task, chunk, prior_errors)
                payloads.update(mapped)
                usage = merge_usage(usage, chunk_usage)
            except (ValueError, json.JSONDecodeError) as error:
                for blueprint in chunk:
                    prior_errors[str(blueprint["id"])] = [
                        f"invalid JSON array from provider: {error}"
                    ]
        return payloads, usage

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(run_chunk, generator_fn, shard_id, task, chunk, prior_errors): chunk
            for task, chunk in chunks
        }
        for future in concurrent.futures.as_completed(futures):
            chunk = futures[future]
            try:
                mapped, chunk_usage = future.result()
                payloads.update(mapped)
                usage = merge_usage(usage, chunk_usage)
            except (ValueError, json.JSONDecodeError) as error:
                for blueprint in chunk:
                    prior_errors[str(blueprint["id"])] = [
                        f"invalid JSON array from provider: {error}"
                    ]

    return payloads, usage


def curate_shard(
    generator_fn: GeneratorFn,
    shard_id: str,
    blueprints: list[dict[str, Any]],
    output_dir: Path,
    chunk_size: int = 5,
    max_workers: int = 4,
    max_validation_retries: int = 2,
    enable_thinking: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    output_path = output_dir / f"{shard_id}.jsonl"
    if resume and output_path.exists():
        count = len(read_jsonl(output_path))
        logger.info("Shard skipped. shard=%s rows=%d", shard_id, count)
        return {
            "shard_id": shard_id,
            "passed": count,
            "total": len(blueprints),
            "failed_ids": (),
            "output_path": str(output_path),
            "usage": empty_usage(),
        }

    seen_sentences = collect_existing_sentences(output_dir, shard_id)
    seen_ids: set[str] = set()
    accepted: dict[str, dict[str, Any]] = {}
    prior_errors: dict[str, list[str]] = {}
    pending = list(blueprints)
    usage = empty_usage()

    for attempt in range(max_validation_retries + 1):
        if not pending:
            break

        grouped: dict[str, list[dict[str, Any]]] = {}
        for blueprint in pending:
            grouped.setdefault(str(blueprint["task"]), []).append(blueprint)

        chunks = [
            (task, items[start : start + chunk_size])
            for task, items in grouped.items()
            for start in range(0, len(items), chunk_size)
        ]
        payloads, attempt_usage = fetch_chunks(
            generator_fn, shard_id, chunks, prior_errors, max_workers
        )
        usage = merge_usage(usage, attempt_usage)

        next_pending: list[dict[str, Any]] = []
        for blueprint in pending:
            row_id = str(blueprint["id"])
            payload = payloads.get(row_id)
            if payload is None:
                prior_errors.setdefault(row_id, [f"{row_id}: missing from provider JSON array"])
                next_pending.append(blueprint)
                continue

            row, conversion_errors = payload_to_chat_row(
                blueprint, payload, enable_thinking=enable_thinking
            )
            if conversion_errors or row is None:
                prior_errors[row_id] = conversion_errors
                next_pending.append(blueprint)
                continue

            validation_errors = validate_row(
                row, existing_sentences=seen_sentences, existing_ids=seen_ids
            )
            if validation_errors:
                prior_errors[row_id] = validation_errors
                next_pending.append(blueprint)
                continue

            seen_sentences.update(extract_course_sentences(row))
            seen_ids.add(row_id)
            accepted[row_id] = row
            prior_errors.pop(row_id, None)

        pending = next_pending
        if pending:
            logger.info(
                "Shard retry scheduled. shard=%s attempt=%d accepted=%d total=%d remaining=%d",
                shard_id,
                attempt + 1,
                len(accepted),
                len(blueprints),
                len(pending),
            )

    ordered = [accepted[str(item["id"])] for item in blueprints if str(item["id"]) in accepted]
    failed_ids = tuple(str(item["id"]) for item in pending)
    saved_path: str | None = None
    if not failed_ids:
        write_jsonl_atomic(output_path, ordered)
        saved_path = str(output_path)

    return {
        "shard_id": shard_id,
        "passed": len(ordered),
        "total": len(blueprints),
        "failed_ids": failed_ids,
        "output_path": saved_path,
        "usage": usage,
    }


def curate_blueprints(
    generator_fn: GeneratorFn,
    blueprints: list[dict[str, Any]],
    output_dir: Path,
    split: str = "train",
    batch_size: int = 30,
    chunk_size: int = 5,
    max_workers: int = 4,
    max_validation_retries: int = 2,
    enable_thinking: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    shards = [
        curate_shard(
            generator_fn=generator_fn,
            shard_id=f"{split}_{start // batch_size + 1:03d}",
            blueprints=blueprints[start : start + batch_size],
            output_dir=output_dir,
            chunk_size=chunk_size,
            max_workers=max_workers,
            max_validation_retries=max_validation_retries,
            enable_thinking=enable_thinking,
            resume=resume,
        )
        for start in range(0, len(blueprints), batch_size)
    ]

    usage = empty_usage()
    for shard in shards:
        usage = merge_usage(usage, shard["usage"])

    return {
        "shards": tuple(shards),
        "passed": sum(shard["passed"] for shard in shards),
        "total": sum(shard["total"] for shard in shards),
        "failed_shards": tuple(shard["shard_id"] for shard in shards if shard["failed_ids"]),
        "usage": usage,
    }
