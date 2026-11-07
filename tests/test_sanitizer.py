from __future__ import annotations

import json
import unittest
from pathlib import Path

from english_coach.sanitizer import collect_split_terms, load_clean_pools, sanitize_blueprints

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_VOCAB = REPO_ROOT / "examples" / "seeds" / "core_vocab.json"
SAMPLE_PHRASES = REPO_ROOT / "examples" / "seeds" / "phrases.json"


class TestSanitizer(unittest.TestCase):
    def test_sanitize_blueprints_when_flagged_terms_present_replaces_without_leakage(self) -> None:
        pools = load_clean_pools(SAMPLE_VOCAB, SAMPLE_PHRASES)
        train_rows = [
            {
                "id": "train-1",
                "task": "course_gen",
                "terms": [
                    {"term": "crappy", "definition": None, "source": "core-vocab"},
                    {"term": "harbor", "definition": "dock area", "source": "core-vocab"},
                ],
            },
            {
                "id": "train-2",
                "task": "phrase_coach",
                "targetTerm": "bullshit around",
                "caseType": "missing_phrase",
            },
        ]
        eval_rows = [
            {
                "id": "eval-1",
                "task": "course_gen",
                "terms": [{"term": "crap", "definition": None, "source": "core-vocab"}],
            }
        ]

        clean_train, clean_eval, report = sanitize_blueprints(train_rows, eval_rows, pools, seed=7)

        self.assertTrue(report["clean"])
        self.assertEqual(len(report["train_replacements"]), 2)
        self.assertEqual(len(report["eval_replacements"]), 1)
        self.assertFalse(collect_split_terms(clean_train) & collect_split_terms(clean_eval))
        self.assertEqual(train_rows[0]["terms"][0]["term"], "crappy")
        self.assertEqual(json.dumps(clean_train).count("bullshit"), 0)


if __name__ == "__main__":
    unittest.main()
