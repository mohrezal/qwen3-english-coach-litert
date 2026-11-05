from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from .blueprints import DEFAULT_SEED, build_blueprints, write_blueprints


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="english-coach",
        description="Pipeline for Qwen3 English Coach data curation, validation, training, evaluation, and LiteRT-LM export.",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)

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

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.verbose:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    return int(args.handler(args))
