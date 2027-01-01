from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from english_coach.cli import main

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DATASET = REPO_ROOT / "data" / "eval.jsonl"
SAMPLE_VOCAB = REPO_ROOT / "examples" / "seeds" / "core_vocab.json"
SAMPLE_PHRASES = REPO_ROOT / "examples" / "seeds" / "phrases.json"


class TestCLI(unittest.TestCase):
    def run_cli(self, arguments: list[str]) -> tuple[int, str]:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(arguments)
        return code, buffer.getvalue()

    def test_validate_when_eval_dataset_passed_reports_all_valid(self) -> None:
        code, output = self.run_cli(["validate", str(EVAL_DATASET)])

        self.assertEqual(code, 0)
        self.assertIn("VALID: 200/200 rows passed", output)

    def test_validate_when_train_and_eval_checked_reports_no_leakage(self) -> None:
        lines = [
            line for line in EVAL_DATASET.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        midpoint = len(lines) // 2

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_train = Path(temp_dir) / "temp_train.jsonl"
            temp_eval = Path(temp_dir) / "temp_eval.jsonl"
            temp_train.write_text("\n".join(lines[:midpoint]) + "\n", encoding="utf-8")
            temp_eval.write_text("\n".join(lines[midpoint:]) + "\n", encoding="utf-8")

            code, output = self.run_cli(
                ["validate", str(temp_train), str(temp_eval), "--eval-file", str(temp_eval)]
            )

        self.assertEqual(code, 0)
        self.assertIn("NO LEAKAGE", output)
        self.assertIn("VALID: 200/200 rows passed", output)

    def test_blueprints_and_sanitize_when_run_together_leave_zero_flagged_terms(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            blueprints_dir = Path(temp_dir) / "blueprints"

            bp_code, bp_output = self.run_cli(
                [
                    "blueprints",
                    "--vocab",
                    str(SAMPLE_VOCAB),
                    "--phrases",
                    str(SAMPLE_PHRASES),
                    "--output-dir",
                    str(blueprints_dir),
                    "--eval-course",
                    "4",
                    "--eval-speaking",
                    "4",
                    "--eval-phrase",
                    "2",
                    "--pilot-course",
                    "2",
                    "--pilot-speaking",
                    "2",
                    "--pilot-phrase",
                    "1",
                    "--train-course",
                    "6",
                    "--train-speaking",
                    "4",
                    "--train-phrase",
                    "2",
                ]
            )
            train_file = next(blueprints_dir.glob("train_blueprints_*.jsonl"))
            eval_file = next(blueprints_dir.glob("eval_blueprints_*.jsonl"))
            san_code, san_output = self.run_cli(
                [
                    "sanitize",
                    "--train",
                    str(train_file),
                    "--eval",
                    str(eval_file),
                    "--vocab",
                    str(SAMPLE_VOCAB),
                    "--phrases",
                    str(SAMPLE_PHRASES),
                ]
            )

        self.assertEqual(bp_code, 0)
        self.assertIn("Wrote 10 eval blueprints", bp_output)
        self.assertEqual(san_code, 0)
        self.assertIn("Remaining flagged: train=0, eval=0, id_overlap=0", san_output)

    def test_evaluate_and_compare_when_json_format_selected_return_valid_json(self) -> None:
        eval_code, eval_output = self.run_cli(["evaluate", str(EVAL_DATASET), "--format", "json"])
        cmp_code, cmp_output = self.run_cli(
            ["compare", str(EVAL_DATASET), str(EVAL_DATASET), "--format", "json"]
        )

        report = json.loads(eval_output)
        comparison = json.loads(cmp_output)

        self.assertEqual(eval_code, 0)
        self.assertEqual(report["strict_pass"], 200)
        self.assertEqual(report["parseable"], 200)
        self.assertEqual(cmp_code, 0)
        self.assertEqual(comparison["deltas"]["strict_pp"], 0.0)


if __name__ == "__main__":
    unittest.main()
