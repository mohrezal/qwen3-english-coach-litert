from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from english_coach.cli import main

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_VOCAB = REPO_ROOT / "examples" / "seeds" / "core_vocab.json"
SAMPLE_PHRASES = REPO_ROOT / "examples" / "seeds" / "phrases.json"


class TestCLI(unittest.TestCase):
    def run_cli(self, arguments: list[str]) -> tuple[int, str]:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(arguments)
        return code, buffer.getvalue()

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


if __name__ == "__main__":
    unittest.main()
