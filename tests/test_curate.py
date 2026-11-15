from __future__ import annotations

import io
import unittest
import urllib.error
from unittest.mock import patch

from english_coach.curate import create_generator, parse_sse_stream, post_json_with_retry


class FakeHttpResponse:
    def __init__(self, body: str, content_type: str = "application/json") -> None:
        self.body = body
        self.headers = {"Content-Type": content_type}

    def read(self) -> bytes:
        return self.body.encode("utf-8")

    def __iter__(self):
        return iter(self.body.splitlines(keepends=True))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestCurate(unittest.TestCase):
    def test_parse_sse_stream_when_chunks_and_usage_present_combines_both(self) -> None:
        events = [
            'data: {"choices":[{"delta":{"content":"[{\\"id\\": \\"1\\""}}]}\n',
            'data: {"choices":[{"delta":{"content": "}]"}}]}\n',
            'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":8,"completion_tokens_details":{"reasoning_tokens":3}}}\n',
            "data: [DONE]\n",
        ]

        text, usage = parse_sse_stream(events)

        self.assertEqual(text, '[{"id": "1"}]')
        self.assertEqual(
            usage,
            {"calls": 1, "prompt_tokens": 12, "completion_tokens": 8, "reasoning_tokens": 3},
        )

    def test_post_json_with_retry_when_rate_limited_respects_retry_after_header(self) -> None:
        error = urllib.error.HTTPError(
            url="https://example.test",
            code=429,
            msg="Too Many Requests",
            hdrs={"Retry-After": "3"},
            fp=io.BytesIO(b'{"error":{"message":"rate limit"}}'),
        )
        waits: list[float] = []

        with patch("urllib.request.urlopen", side_effect=[error, FakeHttpResponse('{"ok": true}')]):
            mode, payload = post_json_with_retry(
                url="https://example.test",
                headers={},
                body={"hello": "world"},
                timeout_seconds=5,
                max_retries=2,
                sleep_fn=waits.append,
            )

        self.assertEqual(mode, "json")
        self.assertEqual(payload, {"ok": True})
        self.assertEqual(waits, [3.0])

    def test_post_json_with_retry_when_retries_exhausted_raises_runtime_error(self) -> None:
        def make_error() -> urllib.error.HTTPError:
            return urllib.error.HTTPError(
                url="https://example.test",
                code=429,
                msg="Too Many Requests",
                hdrs={},
                fp=io.BytesIO(b"quota"),
            )

        with (
            patch("urllib.request.urlopen", side_effect=[make_error(), make_error()]),
            self.assertRaises(RuntimeError),
        ):
            post_json_with_retry(
                url="https://example.test",
                headers={},
                body={},
                timeout_seconds=5,
                max_retries=1,
                sleep_fn=lambda seconds: None,
            )

    def test_create_generator_when_api_key_missing_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            create_generator(provider="gemini", api_key_env="MISSING_KEY_FOR_UNIT_TEST")


if __name__ == "__main__":
    unittest.main()
