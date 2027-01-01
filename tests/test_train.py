from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from english_coach.train import (
    build_export_command,
    build_sft_args,
    compute_sha256,
    load_run_config,
    write_release_manifest,
)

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

    def test_build_export_command_and_manifest_when_called_matches_recipe(self) -> None:
        config = load_run_config(REPO_ROOT / "configs" / "qwen3_0.6b.json")

        command = build_export_command(
            "/tmp/merged", "/tmp/out", config["export"], python_executable="python3"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            bundle = Path(temp_dir) / config["export"]["output_filename"]
            bundle.write_bytes(b"litertlm-test-bytes")
            manifest_path = Path(temp_dir) / "manifest.json"
            manifest = write_release_manifest(bundle, config, manifest_path)
            expected_sha = compute_sha256(bundle)
            manifest_exists = manifest_path.exists()

        self.assertEqual(command[:4], ["python3", "-m", "litert_torch.cli", "export_hf"])
        self.assertIn("--quantization_recipe=dynamic_wi4b32_afp32", command)
        self.assertIn("--cache_length=4096", command)
        self.assertIn("--bundle_litert_lm=True", command)
        self.assertEqual(manifest["sha256"], expected_sha)
        self.assertEqual(manifest["bytes"], len(b"litertlm-test-bytes"))
        self.assertTrue(manifest_exists)

    def test_notebooks_when_inspected_contains_single_parameterized_notebook(self) -> None:
        files = list((REPO_ROOT / "notebooks").glob("*.ipynb"))
        notebook = json.loads(files[0].read_text(encoding="utf-8"))
        code = "\n".join(
            "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
        )

        self.assertEqual([path.name for path in files], ["train_and_export.ipynb"])
        self.assertEqual(notebook["nbformat"], 4)
        self.assertIn('"0.6b"', code)
        self.assertIn('"1.7b"', code)
        self.assertIn("MODEL_PRESET", code)


if __name__ == "__main__":
    unittest.main()
