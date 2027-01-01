from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from .blueprints import DEFAULT_SEED, build_blueprints, write_blueprints
from .curate import create_generator, curate_blueprints
from .evaluate import (
    compare_predictions,
    evaluate_predictions,
    render_comparison_markdown,
    render_evaluation_markdown,
)
from .io import read_jsonl, write_jsonl
from .sanitizer import load_clean_pools, sanitize_blueprints
from .train import export_litertlm, load_run_config, train_and_merge
from .validator import find_split_leakage, validate_file


def handle_validate(args: argparse.Namespace) -> int:
    if args.eval_file:
        leaks = find_split_leakage(args.paths[0], args.eval_file)
        if leaks:
            print(f"LEAKAGE DETECTED ({len(leaks)}):")
            for leak in leaks[:20]:
                print(f"  - {leak}")
            return 1
        print("NO LEAKAGE: 0 overlapping IDs, prompts, vocab sets, transcripts, or phrase keys.")

    reports = [validate_file(path) for path in args.paths]
    total = sum(report["total_rows"] for report in reports)
    passed = sum(report["passed_rows"] for report in reports)
    errors = [
        f"{Path(report['path']).name}: {error}" for report in reports for error in report["errors"]
    ]

    if errors:
        print(f"FAILED: {len(errors)} error(s) across {total} row(s) ({passed} passed):")
        for error in errors[:50]:
            print(f"  - {error}")
        return 1

    print(f"VALID: {passed}/{total} rows passed across {len(args.paths)} file(s).")
    return 0


def handle_blueprints(args: argparse.Namespace) -> int:
    splits = build_blueprints(
        vocab_path=args.vocab,
        phrases_path=args.phrases,
        seed=args.seed,
        eval_course=args.eval_course,
        eval_speaking=args.eval_speaking,
        eval_phrase=args.eval_phrase,
        pilot_course=args.pilot_course,
        pilot_speaking=args.pilot_speaking,
        pilot_phrase=args.pilot_phrase,
        train_course=args.train_course,
        train_speaking=args.train_speaking,
        train_phrase=args.train_phrase,
    )
    written = write_blueprints(splits, args.output_dir)
    for split, path in written.items():
        print(f"Wrote {len(splits[split])} {split} blueprints -> {path}")
    return 0


def handle_sanitize(args: argparse.Namespace) -> int:
    train_rows = read_jsonl(args.train)
    eval_rows = read_jsonl(args.eval)
    pools = load_clean_pools(args.vocab, args.phrases)
    clean_train, clean_eval, report = sanitize_blueprints(
        train_rows, eval_rows, pools, seed=args.seed
    )

    train_out = args.train_out or args.train
    eval_out = args.eval_out or args.eval
    write_jsonl(train_out, clean_train)
    write_jsonl(eval_out, clean_eval)

    print(
        f"Sanitized train ({len(report['train_replacements'])} replaced) -> {train_out}; "
        f"eval ({len(report['eval_replacements'])} replaced) -> {eval_out}"
    )
    print(
        f"Remaining flagged: train={report['remaining_train_flagged']}, "
        f"eval={report['remaining_eval_flagged']}, id_overlap={report['id_overlap']}"
    )
    return 0 if report["clean"] else 1


def handle_curate(args: argparse.Namespace) -> int:
    generator_fn = create_generator(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        timeout_seconds=args.timeout_sec,
        temperature=args.temperature,
        stream=not args.no_stream,
    )
    summary = curate_blueprints(
        generator_fn=generator_fn,
        blueprints=read_jsonl(args.blueprints),
        output_dir=args.output_dir,
        split=args.split,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        max_workers=args.max_workers,
        max_validation_retries=args.max_retries,
        resume=not args.no_resume,
    )
    print(
        f"Curated {summary['passed']}/{summary['total']} rows across "
        f"{len(summary['shards'])} shard(s). Usage: {summary['usage']}"
    )
    if summary["failed_shards"]:
        print(f"Incomplete shards: {', '.join(summary['failed_shards'])}")
        return 1
    return 0


def handle_evaluate(args: argparse.Namespace) -> int:
    report = evaluate_predictions(
        args.predictions, args.reference, args.label, band_source=args.band_source
    )
    output = (
        json.dumps(report, indent=2)
        if args.format == "json"
        else render_evaluation_markdown(report)
    )
    print(output)
    return 0


def handle_compare(args: argparse.Namespace) -> int:
    comparison = compare_predictions(
        args.baseline,
        args.tuned,
        args.reference,
        args.baseline_label,
        args.tuned_label,
        band_source=args.band_source,
    )
    output = (
        json.dumps(comparison, indent=2)
        if args.format == "json"
        else render_comparison_markdown(comparison)
    )
    print(output)
    return 0


def handle_train(args: argparse.Namespace) -> int:
    merged_dir = train_and_merge(
        load_run_config(args.config), args.train, args.eval, args.predictions_out
    )
    print(f"Saved merged 16-bit weights -> {merged_dir}")
    return 0


def handle_export(args: argparse.Namespace) -> int:
    bundle = export_litertlm(
        args.model, args.output_dir, load_run_config(args.config), not args.no_manifest
    )
    print(f"Exported LiteRT-LM bundle -> {bundle}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="english-coach",
        description="Pipeline for Qwen3 English Coach data curation, validation, training, evaluation, and LiteRT-LM export.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_cmd = subparsers.add_parser("validate")
    validate_cmd.add_argument("paths", nargs="+", type=Path)
    validate_cmd.add_argument("--eval-file", type=Path, default=None)
    validate_cmd.set_defaults(handler=handle_validate)

    blueprints_cmd = subparsers.add_parser("blueprints")
    blueprints_cmd.add_argument("--vocab", type=Path, required=True)
    blueprints_cmd.add_argument("--phrases", type=Path, required=True)
    blueprints_cmd.add_argument("--output-dir", type=Path, required=True)
    blueprints_cmd.add_argument("--seed", type=int, default=DEFAULT_SEED)
    blueprints_cmd.add_argument("--eval-course", type=int, default=80)
    blueprints_cmd.add_argument("--eval-speaking", type=int, default=80)
    blueprints_cmd.add_argument("--eval-phrase", type=int, default=40)
    blueprints_cmd.add_argument("--pilot-course", type=int, default=16)
    blueprints_cmd.add_argument("--pilot-speaking", type=int, default=16)
    blueprints_cmd.add_argument("--pilot-phrase", type=int, default=8)
    blueprints_cmd.add_argument("--train-course", type=int, default=2000)
    blueprints_cmd.add_argument("--train-speaking", type=int, default=1750)
    blueprints_cmd.add_argument("--train-phrase", type=int, default=750)
    blueprints_cmd.set_defaults(handler=handle_blueprints)

    sanitize_cmd = subparsers.add_parser("sanitize")
    sanitize_cmd.add_argument("--train", type=Path, required=True)
    sanitize_cmd.add_argument("--eval", type=Path, required=True)
    sanitize_cmd.add_argument("--vocab", type=Path, required=True)
    sanitize_cmd.add_argument("--phrases", type=Path, required=True)
    sanitize_cmd.add_argument("--train-out", type=Path, default=None)
    sanitize_cmd.add_argument("--eval-out", type=Path, default=None)
    sanitize_cmd.add_argument("--seed", type=int, default=202612)
    sanitize_cmd.set_defaults(handler=handle_sanitize)

    curate_cmd = subparsers.add_parser("curate")
    curate_cmd.add_argument("--blueprints", type=Path, required=True)
    curate_cmd.add_argument("--output-dir", type=Path, required=True)
    curate_cmd.add_argument("--split", default="train")
    curate_cmd.add_argument(
        "--provider",
        choices=("gemini", "openai", "openrouter", "openai-compatible"),
        default="gemini",
    )
    curate_cmd.add_argument("--model", default="gemini-2.5-flash")
    curate_cmd.add_argument("--base-url", default=None)
    curate_cmd.add_argument("--api-key-env", default=None)
    curate_cmd.add_argument("--batch-size", type=int, default=30)
    curate_cmd.add_argument("--chunk-size", type=int, default=5)
    curate_cmd.add_argument("--max-workers", type=int, default=4)
    curate_cmd.add_argument("--max-retries", type=int, default=2)
    curate_cmd.add_argument("--timeout-sec", type=int, default=120)
    curate_cmd.add_argument("--temperature", type=float, default=0.7)
    curate_cmd.add_argument("--no-stream", action="store_true")
    curate_cmd.add_argument("--no-resume", action="store_true")
    curate_cmd.set_defaults(handler=handle_curate)

    evaluate_cmd = subparsers.add_parser("evaluate")
    evaluate_cmd.add_argument("predictions", type=Path)
    evaluate_cmd.add_argument("--reference", type=Path, default=None)
    evaluate_cmd.add_argument("--label", default=None)
    evaluate_cmd.add_argument("--format", choices=("markdown", "json"), default="markdown")
    evaluate_cmd.add_argument("--band-source", choices=("target", "reference"), default="target")
    evaluate_cmd.set_defaults(handler=handle_evaluate)

    compare_cmd = subparsers.add_parser("compare")
    compare_cmd.add_argument("baseline", type=Path)
    compare_cmd.add_argument("tuned", type=Path)
    compare_cmd.add_argument("--reference", type=Path, default=None)
    compare_cmd.add_argument("--baseline-label", default="Base")
    compare_cmd.add_argument("--tuned-label", default="Fine-tuned")
    compare_cmd.add_argument("--format", choices=("markdown", "json"), default="markdown")
    compare_cmd.add_argument("--band-source", choices=("target", "reference"), default="target")
    compare_cmd.set_defaults(handler=handle_compare)

    train_cmd = subparsers.add_parser("train")
    train_cmd.add_argument("--config", type=Path, required=True)
    train_cmd.add_argument("--train", type=Path, required=True)
    train_cmd.add_argument("--eval", type=Path, required=True)
    train_cmd.add_argument("--predictions-out", type=Path, default=None)
    train_cmd.set_defaults(handler=handle_train)

    export_cmd = subparsers.add_parser("export")
    export_cmd.add_argument("--config", type=Path, required=True)
    export_cmd.add_argument("--model", type=Path, required=True)
    export_cmd.add_argument("--output-dir", type=Path, required=True)
    export_cmd.add_argument("--no-manifest", action="store_true")
    export_cmd.set_defaults(handler=handle_export)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.verbose:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    return int(args.handler(args))
