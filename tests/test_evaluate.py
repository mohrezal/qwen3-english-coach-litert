from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from english_coach.evaluate import (
    compare_predictions,
    evaluate_predictions,
    render_comparison_markdown,
    render_evaluation_markdown,
)
from english_coach.prompts import (
    TASK_COURSE_GEN,
    TASK_FREE_SPEAK_EVAL,
    TASK_PHRASE_COACH,
    build_chat_row,
    build_course_prompt,
    build_phrase_prompt,
    build_rubric_prompt,
)


class TestEvaluate(unittest.TestCase):
    def test_compare_predictions_when_tuned_fixes_all_rows_computes_exact_deltas(self) -> None:
        course_user = build_course_prompt(["Daily"], [{"term": "harbor"}])
        rubric_user = build_rubric_prompt(
            "Work", "How do you focus?", "i like work with quiet music in morning", word_count=8
        )
        phrase_user = build_phrase_prompt("ask out", "Did he call?", "he wanted ask her outside")

        baseline_rows = [
            build_chat_row("course-1", TASK_COURSE_GEN, course_user, "The harbor is nice."),
            build_chat_row(
                "rubric-1",
                TASK_FREE_SPEAK_EVAL,
                rubric_user,
                "GRA_BAND: 7\nLR_BAND: 7\nVERDICT: Good!\nUPGRADES:\nnone",
                meta={"targetBand": 5.0},
            ),
            build_chat_row(
                "phrase-1",
                TASK_PHRASE_COACH,
                phrase_user,
                "You should ask her out.",
                meta={"caseType": "awkward_grammar"},
            ),
        ]
        tuned_rows = [
            build_chat_row(
                "course-1",
                TASK_COURSE_GEN,
                course_user,
                "TITLE: Quiet Harbor Walk\n1. We met near the quiet harbor after work.",
            ),
            build_chat_row(
                "rubric-1",
                TASK_FREE_SPEAK_EVAL,
                rubric_user,
                "GRA_BAND: 5\nLR_BAND: 5\nVERDICT: Add missing articles and fix the verb form after like.\nUPGRADES:\nGrammar | i like work -> I like working | Like takes a gerund here.\nGrammar | in morning -> in the morning | Morning requires the article the.",
                meta={"targetBand": 5.0},
            ),
            build_chat_row(
                "phrase-1",
                TASK_PHRASE_COACH,
                phrase_user,
                "USED: NO\nFEEDBACK: Use ask out instead of ask outside for inviting someone.\nBETTER: He wanted to ask her out after dinner.",
                meta={"caseType": "awkward_grammar"},
            ),
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            baseline_path = Path(temp_dir) / "baseline.jsonl"
            tuned_path = Path(temp_dir) / "tuned.jsonl"
            baseline_path.write_text(
                "\n".join(json.dumps(row) for row in baseline_rows) + "\n", encoding="utf-8"
            )
            tuned_path.write_text(
                "\n".join(json.dumps(row) for row in tuned_rows) + "\n", encoding="utf-8"
            )

            baseline_report = evaluate_predictions(baseline_path, label="Base")
            comparison = compare_predictions(
                baseline_path, tuned_path, baseline_label="Base", tuned_label="Tuned"
            )

        comparison_md = render_comparison_markdown(comparison)
        single_md = render_evaluation_markdown(baseline_report)

        self.assertEqual(baseline_report["parseable"], 0)
        self.assertEqual(baseline_report["strict_pass"], 0)
        self.assertAlmostEqual(baseline_report["band_mae"], 2.0, places=2)
        self.assertEqual(comparison["tuned"]["parseable"], 3)
        self.assertEqual(comparison["tuned"]["strict_pass"], 3)
        self.assertAlmostEqual(comparison["tuned"]["band_mae"], 0.0, places=2)
        self.assertIn("**+100.0 pp**", comparison_md)
        self.assertIn("**-2.00**", comparison_md)
        self.assertIn("Top strict-validation error buckets:", single_md)
        self.assertEqual(comparison["deltas"]["band_mae"], -2.0)


if __name__ == "__main__":
    unittest.main()
