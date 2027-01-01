from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from english_coach.curate import (
    create_generator,
    curate_shard,
    normalize_band_integers,
    parse_json_array,
    parse_sse_stream,
    payload_to_chat_row,
    post_json_with_retry,
    strip_response_wrappers,
)
from english_coach.prompts import TASK_COURSE_GEN, TASK_FREE_SPEAK_EVAL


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

    def test_parse_json_array_when_wrapped_in_think_and_fences_returns_items(self) -> None:
        raw = '<think>hmm</think>\n```json\n[{"id": "a"}]\n```'

        self.assertEqual(strip_response_wrappers(raw), '[{"id": "a"}]')
        self.assertEqual(parse_json_array(raw), [{"id": "a"}])

    def test_normalize_band_integers_when_decimals_present_truncates_to_integers(self) -> None:
        result = normalize_band_integers("GRA_BAND: 5.5\nLR_BAND: 6.0\nVERDICT: Ok.")

        self.assertIn("GRA_BAND: 5", result)
        self.assertIn("LR_BAND: 6", result)

    def test_payload_to_chat_row_when_free_speak_valid_normalizes_bands(self) -> None:
        blueprint = {
            "id": "rubric-1",
            "task": TASK_FREE_SPEAK_EVAL,
            "topicTitle": "Work",
            "question": "How do you focus?",
            "targetBand": 5.0,
        }
        payload = {
            "id": "rubric-1",
            "transcript": "i work in office every day and it help me focus",
            "wordCount": 11,
            "fillerCount": 0,
            "pauseCount": 1,
            "assistantOutput": (
                "GRA_BAND: 5.0\nLR_BAND: 5.0\n"
                "VERDICT: Add articles and check verb agreement.\n"
                "UPGRADES:\n"
                "Grammar | in office -> in the office | Office needs the article the.\n"
                "Grammar | it help me -> it helps me | Singular subject needs helps."
            ),
        }

        row, errors = payload_to_chat_row(blueprint, payload)

        self.assertEqual(errors, [])
        assert row is not None
        self.assertIn("GRA_BAND: 5\n", row["messages"][2]["content"])

    def test_curate_shard_when_validation_fails_retries_with_feedback_and_resumes(self) -> None:
        blueprint = {
            "id": "course-1",
            "task": TASK_COURSE_GEN,
            "level": "B1",
            "setting": "at a cafe",
            "tone": "friendly",
            "decks": ["Daily"],
            "terms": [{"term": "harbor", "definition": "sheltered water where ships dock"}],
        }
        replies = [
            json.dumps(
                [
                    {
                        "id": "course-1",
                        "assistantOutput": "TITLE: Coffee Shop\n1. Let us meet near the station today.",
                    }
                ]
            ),
            json.dumps(
                [
                    {
                        "id": "course-1",
                        "assistantOutput": "TITLE: Quiet Harbor Walk\n1. We walked past the quiet harbor before dinner.",
                    }
                ]
            ),
        ]
        prompts: list[str] = []

        def fake_generator(prompt: str) -> tuple[str, dict[str, int]]:
            prompts.append(prompt)
            return replies.pop(0), {
                "calls": 1,
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "reasoning_tokens": 0,
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            first = curate_shard(
                generator_fn=fake_generator,
                shard_id="train_001",
                blueprints=[blueprint],
                output_dir=Path(temp_dir),
                chunk_size=5,
                max_workers=1,
                max_validation_retries=2,
            )
            resumed = curate_shard(
                generator_fn=fake_generator,
                shard_id="train_001",
                blueprints=[blueprint],
                output_dir=Path(temp_dir),
                resume=True,
            )

        self.assertEqual(first["passed"], 1)
        self.assertEqual(first["failed_ids"], ())
        self.assertIsNotNone(first["output_path"])
        self.assertIn("FIX THESE PREVIOUS VALIDATION ERROR(S)", prompts[1])
        self.assertEqual(first["usage"]["calls"], 2)
        self.assertEqual(resumed["passed"], 1)
        self.assertEqual(len(prompts), 2)


if __name__ == "__main__":
    unittest.main()
