from __future__ import annotations

import unittest

from english_coach.prompts import (
    COURSE_SYSTEM_PROMPT,
    FREE_SPEAK_SYSTEM_PROMPT,
    PHRASE_COACH_SYSTEM_PROMPT,
    TASK_COURSE_GEN,
    TASK_FREE_SPEAK_EVAL,
    TASK_PHRASE_COACH,
    VALID_TASKS,
    build_chat_row,
    build_course_prompt,
    build_generation_prompt,
    build_phrase_prompt,
    build_rubric_prompt,
    get_system_prompt,
)


class TestPrompts(unittest.TestCase):
    def test_get_system_prompt_when_task_known_returns_expected_prompt(self) -> None:
        self.assertEqual(VALID_TASKS, (TASK_COURSE_GEN, TASK_FREE_SPEAK_EVAL, TASK_PHRASE_COACH))
        self.assertEqual(get_system_prompt(TASK_COURSE_GEN), COURSE_SYSTEM_PROMPT)
        self.assertEqual(get_system_prompt(TASK_FREE_SPEAK_EVAL), FREE_SPEAK_SYSTEM_PROMPT)
        self.assertEqual(get_system_prompt(TASK_PHRASE_COACH), PHRASE_COACH_SYSTEM_PROMPT)

    def test_get_system_prompt_when_task_unknown_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            get_system_prompt("unknown_task")

    def test_build_course_prompt_when_definitions_long_truncates_and_disables_thinking(
        self,
    ) -> None:
        decks = ["Daily Phrases", "  "]
        terms = [
            {
                "term": "community",
                "definition": "a group of people who share a common idea or interest. extra",
            },
            {"term": "report"},
        ]

        prompt = build_course_prompt(decks, terms, enable_thinking=False)

        self.assertIn("Decks: Daily Phrases", prompt)
        self.assertIn("Write 2 natural everyday spoken English sentences", prompt)
        self.assertIn("- community (meaning: a group of people who share a common idea or)", prompt)
        self.assertIn("- report", prompt)
        self.assertTrue(prompt.endswith("Output: /no_think"))

    def test_build_course_prompt_when_decks_empty_uses_default_label(self) -> None:
        prompt = build_course_prompt([], [{"term": "week"}], enable_thinking=True)

        self.assertIn("Decks: Imported Deck", prompt)
        self.assertTrue(prompt.endswith("Output:"))

    def test_build_rubric_prompt_when_facts_provided_includes_measured_line(self) -> None:
        prompt = build_rubric_prompt(
            topic_title="Time Management",
            question="What is your biggest time-waster?",
            transcript="  um   i scroll my phone  ",
            word_count=5,
            filler_count=1,
            pause_count=2,
        )

        self.assertIn("Measured facts: 5 words, 2 pauses, 1 fillers.", prompt)
        self.assertIn('Transcript: "um i scroll my phone"', prompt)
        self.assertTrue(prompt.endswith("/no_think"))

    def test_build_phrase_prompt_when_called_appends_no_think(self) -> None:
        prompt = build_phrase_prompt("get out", "How can I help?", "i want get out from here")

        self.assertIn("Target phrase: get out", prompt)
        self.assertTrue(prompt.endswith("Output: /no_think"))

    def test_build_chat_row_when_called_trims_assistant_message(self) -> None:
        row = build_chat_row(
            "row-1",
            TASK_PHRASE_COACH,
            "user text",
            "  USED: YES\nFEEDBACK: Clear.\nBETTER: Ok.  ",
        )

        self.assertEqual([msg["role"] for msg in row["messages"]], ["system", "user", "assistant"])
        self.assertEqual(row["messages"][2]["content"], "USED: YES\nFEEDBACK: Clear.\nBETTER: Ok.")

    def test_build_generation_prompt_when_valid_blueprint_formats_each_task(self) -> None:
        course_prompt = build_generation_prompt(
            {
                "id": "course-1",
                "task": TASK_COURSE_GEN,
                "setting": "at a cafe",
                "level": "B1",
                "tone": "friendly",
                "terms": [{"term": "umbrella", "definition": "rain shield"}],
            }
        )
        rubric_prompt = build_generation_prompt(
            {
                "id": "rubric-1",
                "task": TASK_FREE_SPEAK_EVAL,
                "topicTitle": "Work",
                "question": "How do you focus?",
                "targetBand": 5.5,
                "targetWords": 70,
                "flawProfile": "minor tense errors",
            }
        )
        phrase_prompt = build_generation_prompt(
            {
                "id": "phrase-1",
                "task": TASK_PHRASE_COACH,
                "targetTerm": "ask out",
                "setting": "at a cafe",
                "caseType": "natural_correct",
            }
        )

        self.assertIn("course-1", course_prompt)
        self.assertIn("umbrella", course_prompt)
        self.assertIn("2 to 4", rubric_prompt)
        self.assertIn("VERDICT", rubric_prompt)
        self.assertIn("USED: YES", phrase_prompt)


if __name__ == "__main__":
    unittest.main()
