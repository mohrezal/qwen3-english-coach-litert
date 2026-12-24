from __future__ import annotations

import unittest
from pathlib import Path

from english_coach.train import build_sft_args, load_run_config

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestTrain(unittest.TestCase):
    def test_build_sft_args_when_configs_loaded_uses_expected_warmup_fields(self) -> None:
        small = load_run_config(REPO_ROOT / "configs" / "qwen3_0.6b.json")
        standard = load_run_config(REPO_ROOT / "configs" / "qwen3_1.7b.json")

        small_args = build_sft_args(small)
        standard_args = build_sft_args(standard)

        self.assertEqual(small["base_model"], "Qwen/Qwen3-0.6B")
        self.assertFalse(small["training"]["enable_thinking"])
        self.assertEqual(small_args["warmup_ratio"], 0.05)
        self.assertNotIn("warmup_steps", small_args)
        self.assertEqual(standard["base_model"], "Qwen/Qwen3-1.7B")
        self.assertEqual(standard_args["warmup_steps"], 45)
        self.assertEqual(standard_args["per_device_train_batch_size"], 2)
        self.assertEqual(standard_args["gradient_accumulation_steps"], 8)


if __name__ == "__main__":
    unittest.main()
