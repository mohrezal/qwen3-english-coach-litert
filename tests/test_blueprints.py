from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from english_coach.blueprints import build_blueprints, write_blueprints

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_VOCAB = REPO_ROOT / "examples" / "seeds" / "core_vocab.json"
SAMPLE_PHRASES = REPO_ROOT / "examples" / "seeds" / "phrases.json"


class TestBlueprints(unittest.TestCase):
    def test_build_blueprints_when_same_seed_produces_identical_non_overlapping_splits(
        self,
    ) -> None:
        kwargs = {
            "seed": 42,
            "eval_course": 6,
            "eval_speaking": 6,
            "eval_phrase": 4,
            "pilot_course": 4,
            "pilot_speaking": 4,
            "pilot_phrase": 2,
            "train_course": 12,
            "train_speaking": 10,
            "train_phrase": 6,
            "item_counts": (2, 3, 4),
        }

        first = build_blueprints(SAMPLE_VOCAB, SAMPLE_PHRASES, **kwargs)
        second = build_blueprints(SAMPLE_VOCAB, SAMPLE_PHRASES, **kwargs)

        self.assertEqual(first, second)

        all_ids = [row["id"] for rows in first.values() for row in rows]
        self.assertEqual(len(all_ids), len(set(all_ids)))

        eval_course_sets = {
            tuple(sorted(term["term"].lower() for term in row["terms"]))
            for row in first["eval"]
            if row["task"] == "course_gen"
        }
        train_course_sets = {
            tuple(sorted(term["term"].lower() for term in row["terms"]))
            for row in first["train"]
            if row["task"] == "course_gen"
        }
        self.assertFalse(eval_course_sets & train_course_sets)

        eval_phrase_keys = {
            (row["targetTerm"].lower(), row["caseType"])
            for row in first["eval"]
            if row["task"] == "phrase_coach"
        }
        train_phrase_keys = {
            (row["targetTerm"].lower(), row["caseType"])
            for row in first["train"]
            if row["task"] == "phrase_coach"
        }
        self.assertFalse(eval_phrase_keys & train_phrase_keys)

    def test_write_blueprints_when_called_writes_all_three_split_files(self) -> None:
        splits = build_blueprints(
            SAMPLE_VOCAB,
            SAMPLE_PHRASES,
            seed=7,
            eval_course=2,
            eval_speaking=2,
            eval_phrase=1,
            pilot_course=1,
            pilot_speaking=1,
            pilot_phrase=1,
            train_course=2,
            train_speaking=2,
            train_phrase=1,
            item_counts=(2, 3),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            written = write_blueprints(splits, Path(temp_dir))
            existing = {name: path.exists() for name, path in written.items()}

        self.assertEqual(existing, {"eval": True, "pilot": True, "train": True})


if __name__ == "__main__":
    unittest.main()
