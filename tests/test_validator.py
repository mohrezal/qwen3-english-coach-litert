from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from english_coach.prompts import (
    TASK_COURSE_GEN,
    TASK_FREE_SPEAK_EVAL,
    TASK_PHRASE_COACH,
    build_chat_row,
    build_course_prompt,
    build_phrase_prompt,
    build_rubric_prompt,
)
from english_coach.validator import (
    contains_target_term,
    expand_word_forms,
    find_split_leakage,
    is_definition_copied,
    is_parseable_schema,
    validate_file,
    validate_row,
)


class TestValidator(unittest.TestCase):
    def test_expand_word_forms_when_verb_irregular_or_regular_includes_inflections(self) -> None:
        self.assertIn("drew", expand_word_forms("draw"))
        self.assertIn("forgotten", expand_word_forms("forget"))
        self.assertIn("stopped", expand_word_forms("stop"))
        self.assertIn("studies", expand_word_forms("study"))
        self.assertIn("making", expand_word_forms("make"))

    def test_contains_target_term_when_phrasal_verb_separated_returns_true(self) -> None:
        self.assertTrue(contains_target_term("ask out", "She decided to ask him out for coffee."))
        self.assertTrue(contains_target_term("put off", "We put the meeting off until Friday."))
        self.assertTrue(contains_target_term("break", "He broke his favorite mug yesterday."))

    def test_contains_target_term_when_particle_missing_returns_false(self) -> None:
        self.assertFalse(contains_target_term("ask out", "She asked him to leave the building."))

    def test_is_definition_copied_when_overlap_high_returns_true(self) -> None:
        definition = "period seven days starting sunday"

        self.assertTrue(
            is_definition_copied(definition, "A week is a period of seven days starting on Sunday.")
        )
        self.assertFalse(
            is_definition_copied(definition, "The movie stayed in theaters for a whole week.")
        )

    def test_validate_row_when_course_valid_returns_no_errors(self) -> None:
        user = build_course_prompt(
            ["Daily Phrases"],
            [{"term": "draw", "definition": "make lines on paper"}, {"term": "ask out"}],
        )
        assistant = (
            "TITLE: Talking About Art Plans\n"
            "1. The artist drew a quiet harbor scene yesterday.\n"
            "2. Sam finally decided to ask her out tonight."
        )
        row = build_chat_row("course-1", TASK_COURSE_GEN, user, assistant)

        errors = validate_row(row)
        parseable, _ = is_parseable_schema(row)

        self.assertEqual(errors, [])
        self.assertTrue(parseable)

    def test_validate_row_when_course_has_formatting_and_term_errors_reports_all(self) -> None:
        user = build_course_prompt(["Daily"], [{"term": "umbrella"}])
        assistant = (
            "TITLE: **Rainy Day.**\n"
            "1. <think>reasoning</think> Don\u2019t forget your coat before walking outside today."
        )
        row = build_chat_row("course-bad", TASK_COURSE_GEN, user, assistant)

        error_text = "\n".join(validate_row(row))

        self.assertIn("<think>", error_text)
        self.assertIn("markdown", error_text)
        self.assertIn("smart quotes", error_text)
        self.assertIn("missing target term", error_text)

    def test_validate_row_when_free_speak_valid_returns_no_errors(self) -> None:
        user = build_rubric_prompt(
            topic_title="Food",
            question="What do you like to eat?",
            transcript="i really like eat pasta with my friends on friday night",
            word_count=11,
        )
        assistant = (
            "GRA_BAND: 5\n"
            "LR_BAND: 5\n"
            "VERDICT: Use the infinitive or gerund after like and check plural nouns.\n"
            "UPGRADES:\n"
            "Grammar | like eat pasta -> like eating pasta | Like takes a gerund or infinitive here.\n"
            "Grammar | on friday night -> on Friday nights | Use plural for repeated weekly habits."
        )
        row = build_chat_row(
            "rubric-1", TASK_FREE_SPEAK_EVAL, user, assistant, meta={"targetBand": 5.0}
        )

        errors = validate_row(row)
        parseable, _ = is_parseable_schema(row)

        self.assertEqual(errors, [])
        self.assertTrue(parseable)

    def test_validate_row_when_free_speak_breaks_rules_reports_every_violation(self) -> None:
        user = build_rubric_prompt(
            topic_title="Work",
            question="How do you focus?",
            transcript="i always put phone away so i focus better",
            word_count=9,
        )
        assistant = (
            "GRA_BAND: 8\n"
            "LR_BAND: 8\n"
            "VERDICT: Great job! That sounds like a Band 8 IELTS answer!\n"
            "UPGRADES:\n"
            "Grammar | i hide my laptop -> I hide my laptop | sounds better"
        )
        row = build_chat_row(
            "rubric-bad", TASK_FREE_SPEAK_EVAL, user, assistant, meta={"targetBand": 5.0}
        )

        error_text = "\n".join(validate_row(row))

        self.assertIn("drifts >1.5", error_text)
        self.assertIn("banned flattery", error_text)
        self.assertIn("IELTS/band/score", error_text)
        self.assertIn("not verbatim in transcript", error_text)
        self.assertIn("too vague", error_text)
        self.assertIn("at least 2 UPGRADES", error_text)

    def test_validate_row_when_phrase_coach_mismatches_case_type_reports_errors(self) -> None:
        user = build_phrase_prompt("get out", "How can I help?", "i want get out from hotel")
        valid_output = (
            "USED: NO\n"
            "FEEDBACK: Use get out of a place rather than get out from it.\n"
            "BETTER: I want to get out of the hotel early tomorrow."
        )
        invalid_output = (
            "USED: YES\nFEEDBACK: Great job!\nBETTER: I want to leave the hotel early tomorrow."
        )
        valid_row = build_chat_row(
            "phrase-1", TASK_PHRASE_COACH, user, valid_output, meta={"caseType": "awkward_grammar"}
        )
        invalid_row = build_chat_row(
            "phrase-2",
            TASK_PHRASE_COACH,
            user,
            invalid_output,
            meta={"caseType": "awkward_grammar"},
        )

        valid_errors = validate_row(valid_row)
        invalid_text = "\n".join(validate_row(invalid_row))

        self.assertEqual(valid_errors, [])
        self.assertIn("requires USED: NO", invalid_text)
        self.assertIn("banned flattery", invalid_text)
        self.assertIn("missing target phrase", invalid_text)

    def test_validate_file_when_sentences_duplicate_reports_failure(self) -> None:
        user = build_course_prompt(["Daily"], [{"term": "harbor"}])
        assistant = (
            "TITLE: Quiet Harbor Evening\n1. The ferry docked safely near the harbor tonight."
        )
        first = build_chat_row("dup-1", TASK_COURSE_GEN, user, assistant)
        second = build_chat_row("dup-2", TASK_COURSE_GEN, user, assistant)

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "duplicates.jsonl"
            path.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n", encoding="utf-8")

            report = validate_file(path)

        self.assertEqual(report["total_rows"], 2)
        self.assertEqual(report["passed_rows"], 1)
        self.assertTrue(any("duplicate sentence" in error for error in report["errors"]))

    def test_find_split_leakage_when_splits_overlap_reports_all_leak_types(self) -> None:
        course_user = build_course_prompt(["Daily"], [{"term": "harbor"}, {"term": "ferry"}])
        rubric_user = build_rubric_prompt("Work", "Q?", "same transcript here", word_count=3)
        phrase_user = build_phrase_prompt("ask out", "Q?", "hello")
        train_rows = [
            build_chat_row(
                "train-1",
                TASK_COURSE_GEN,
                course_user,
                "TITLE: Harbor View\n1. Ferry docked at harbor.",
            ),
            build_chat_row(
                "train-2",
                TASK_FREE_SPEAK_EVAL,
                rubric_user,
                "GRA_BAND: 5\nLR_BAND: 5\nVERDICT: Ok.\nUPGRADES:\nGrammar | same -> similar | Explain.",
            ),
            build_chat_row(
                "train-3",
                TASK_PHRASE_COACH,
                phrase_user,
                "USED: YES\nFEEDBACK: Clear.\nBETTER: I will ask her out tonight.",
                meta={"targetTerm": "ask out", "caseType": "natural_correct"},
            ),
        ]
        eval_rows = [
            build_chat_row(
                "eval-1", TASK_COURSE_GEN, course_user, "TITLE: Another View\n1. Ferry left harbor."
            ),
            build_chat_row(
                "eval-2",
                TASK_FREE_SPEAK_EVAL,
                rubric_user,
                "GRA_BAND: 5\nLR_BAND: 5\nVERDICT: Ok.\nUPGRADES:\nGrammar | same -> similar | Explain.",
            ),
            build_chat_row(
                "eval-3",
                TASK_PHRASE_COACH,
                phrase_user,
                "USED: YES\nFEEDBACK: Clear.\nBETTER: Let us ask him out today.",
                meta={"targetTerm": "ask out", "caseType": "natural_correct"},
            ),
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            train_path = Path(temp_dir) / "train.jsonl"
            eval_path = Path(temp_dir) / "eval.jsonl"
            train_path.write_text(
                "\n".join(json.dumps(row) for row in train_rows) + "\n", encoding="utf-8"
            )
            eval_path.write_text(
                "\n".join(json.dumps(row) for row in eval_rows) + "\n", encoding="utf-8"
            )

            leaks = find_split_leakage(train_path, eval_path)

        self.assertTrue(any("vocab-set overlap" in leak for leak in leaks))
        self.assertTrue(any("transcript overlap" in leak for leak in leaks))
        self.assertTrue(any("phrase_coach key overlap" in leak for leak in leaks))


if __name__ == "__main__":
    unittest.main()
