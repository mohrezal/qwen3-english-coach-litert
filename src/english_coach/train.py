from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .io import read_jsonl, write_jsonl

logger = logging.getLogger(__name__)


def load_run_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_sft_args(config: dict[str, Any]) -> dict[str, Any]:
    training = config["training"]
    args: dict[str, Any] = {
        "output_dir": training["output_dir"],
        "dataset_text_field": "text",
        "max_seq_length": int(training["max_seq_length"]),
        "per_device_train_batch_size": int(training["per_device_train_batch_size"]),
        "gradient_accumulation_steps": int(training["gradient_accumulation_steps"]),
        "num_train_epochs": int(training["epochs"]),
        "learning_rate": float(training["learning_rate"]),
        "lr_scheduler_type": str(training["lr_scheduler_type"]),
        "fp16": bool(training["fp16"]),
        "bf16": bool(training["bf16"]),
        "logging_steps": int(training["logging_steps"]),
        "eval_strategy": "steps",
        "eval_steps": int(training["eval_steps"]),
        "save_steps": int(training["save_steps"]),
        "save_total_limit": int(training["save_total_limit"]),
        "seed": int(training["seed"]),
        "report_to": "none",
    }

    if training.get("warmup_steps") is not None:
        args["warmup_steps"] = int(training["warmup_steps"])
    elif training.get("warmup_ratio") is not None:
        args["warmup_ratio"] = float(training["warmup_ratio"])

    return args


def load_training_libraries() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import torch
        from datasets import Dataset
        from trl import SFTConfig, SFTTrainer
        from unsloth import FastLanguageModel
    except ImportError as error:
        raise RuntimeError(
            "Training dependencies are not installed. Install with: uv sync --extra train"
        ) from error

    return torch, Dataset, SFTConfig, SFTTrainer, FastLanguageModel


def format_chat_texts(
    rows: list[dict[str, Any]], tokenizer: Any, enable_thinking: bool
) -> list[str]:
    return [
        tokenizer.apply_chat_template(
            row["messages"],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
        )
        for row in rows
    ]


def generate_eval_predictions(
    model: Any,
    tokenizer: Any,
    eval_path: Path,
    output_path: Path,
    max_new_tokens: int = 260,
    enable_thinking: bool = False,
) -> Path:
    torch, _, _, _, fast_language_model = load_training_libraries()
    fast_language_model.for_inference(model)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None

    rows = read_jsonl(eval_path)
    predictions: list[dict[str, Any]] = []

    for index, row in enumerate(rows, start=1):
        prompt = tokenizer.apply_chat_template(
            row["messages"][:2],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

        reply = tokenizer.decode(
            generated[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
        ).strip()
        predictions.append(
            {
                "id": row["id"],
                "task": row["task"],
                "meta": row.get("meta", {}),
                "messages": [*row["messages"][:2], {"role": "assistant", "content": reply}],
            }
        )
        if index % 50 == 0:
            logger.info("Evaluation progress. done=%d total=%d", index, len(rows))

    return write_jsonl(output_path, predictions)


def train_and_merge(
    config: dict[str, Any],
    train_path: Path,
    eval_path: Path,
    predictions_output_path: Path | None = None,
) -> Path:
    _, dataset_cls, sft_config_cls, sft_trainer_cls, fast_language_model = load_training_libraries()
    lora = config["lora"]
    training = config["training"]
    enable_thinking = bool(training["enable_thinking"])

    model, tokenizer = fast_language_model.from_pretrained(
        model_name=config["base_model"],
        max_seq_length=int(training["max_seq_length"]),
        dtype=None,
        load_in_4bit=bool(training["load_in_4bit"]),
    )
    model = fast_language_model.get_peft_model(
        model,
        r=int(lora["r"]),
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora["dropout"]),
        target_modules=list(lora["target_modules"]),
        bias=str(lora["bias"]),
        use_gradient_checkpointing=str(lora["use_gradient_checkpointing"]),
        random_state=int(training["seed"]),
    )

    train_dataset = dataset_cls.from_dict(
        {"text": format_chat_texts(read_jsonl(train_path), tokenizer, enable_thinking)}
    )
    eval_dataset = dataset_cls.from_dict(
        {"text": format_chat_texts(read_jsonl(eval_path), tokenizer, enable_thinking)}
    )

    trainer = sft_trainer_cls(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=sft_config_cls(**build_sft_args(config)),
    )
    trainer.train()

    merged_dir = Path(training["merged_dir"])
    merged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")

    if predictions_output_path is not None:
        generate_eval_predictions(
            model=model,
            tokenizer=tokenizer,
            eval_path=eval_path,
            output_path=predictions_output_path,
            max_new_tokens=int(training["max_new_tokens_eval"]),
            enable_thinking=enable_thinking,
        )

    return merged_dir


def build_export_command(
    model_path: str | Path,
    output_dir: str | Path,
    export_config: dict[str, Any],
    python_executable: str | None = None,
) -> list[str]:
    return [
        python_executable or sys.executable,
        "-m",
        "litert_torch.cli",
        "export_hf",
        f"--model={model_path}",
        f"--output_dir={output_dir}",
        f"--quantization_recipe={export_config['quantization_recipe']}",
        f"--cache_length={export_config['cache_length']}",
        f"--bundle_litert_lm={export_config['bundle_litert_lm']}",
    ]


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        while chunk := file_handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_release_manifest(
    bundle_path: Path, config: dict[str, Any], manifest_path: Path
) -> dict[str, Any]:
    export_config = config["export"]
    manifest = {
        "name": config["name"],
        "base_model": config["base_model"],
        "license": config.get("license", "apache-2.0"),
        "filename": bundle_path.name,
        "bytes": bundle_path.stat().st_size,
        "sha256": compute_sha256(bundle_path),
        "quantization_recipe": export_config["quantization_recipe"],
        "cache_length": export_config["cache_length"],
        "recommended_ram": export_config["recommended_ram_gb"],
        "enable_thinking": bool(config["training"]["enable_thinking"]),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def export_litertlm(
    model_path: Path,
    output_dir: Path,
    config: dict[str, Any],
    write_manifest: bool = True,
) -> Path:
    build_dir = output_dir / "_litertlm_build"
    build_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(build_export_command(model_path, build_dir, config["export"]), check=True)

    generated = build_dir / "model.litertlm"
    if not generated.exists():
        raise FileNotFoundError(f"Expected LiteRT-LM bundle not found at {generated}")

    final_bundle = output_dir / config["export"]["output_filename"]
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(generated), str(final_bundle))
    shutil.rmtree(build_dir, ignore_errors=True)

    if write_manifest:
        write_release_manifest(
            final_bundle, config, output_dir / f"{final_bundle.stem}.manifest.json"
        )

    return final_bundle
