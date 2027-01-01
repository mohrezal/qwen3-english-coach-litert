from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from .io import write_jsonl
from .lexicon import (
    DECK_NAMES,
    FLAW_PROFILES,
    LEVELS,
    PHRASE_CASES,
    SETTINGS,
    SPEAKING_TOPICS,
    TONES,
)
from .prompts import TASK_COURSE_GEN, TASK_FREE_SPEAK_EVAL, TASK_PHRASE_COACH

DEFAULT_SEED = 20261221


def load_seed_pools(vocab_path: Path, phrases_path: Path) -> dict[str, list[dict[str, Any]]]:
    raw_vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    raw_phrases = json.loads(phrases_path.read_text(encoding="utf-8"))

    vocab = [
        {
            "term": str(item["term"]).strip(),
            "definition": item.get("definition"),
            "band": str(item.get("band", "B1")).upper(),
            "source": str(item.get("source", "core-vocab")),
        }
        for item in raw_vocab
        if str(item.get("term", "")).strip()
    ]
    phrases = [
        {
            "term": str(item["term"]).strip(),
            "definition": item.get("definition"),
            "band": str(item.get("band", "B2")).upper(),
            "source": str(item.get("source", "phrases")),
        }
        for item in raw_phrases
        if str(item.get("term", "")).strip()
    ]

    if not vocab:
        raise ValueError(f"Vocabulary seed file {vocab_path} contains no usable terms.")
    if not phrases:
        raise ValueError(f"Phrase seed file {phrases_path} contains no usable terms.")

    buckets = {
        level: [item for item in vocab if item["band"] == level] or list(vocab) for level in LEVELS
    }
    return {
        "A2": buckets["A2"],
        "B1": buckets["B1"] + phrases,
        "B2": buckets["B2"] + phrases,
        "C1": buckets["C1"] + phrases,
        "phrases": phrases,
    }


def make_course_blueprint(
    rng: random.Random,
    blueprint_id: str,
    pools: dict[str, list[dict[str, Any]]],
    used_sets: set[tuple[str, ...]],
    drop_definition_rate: float,
    item_counts: tuple[int, ...],
) -> dict[str, Any]:
    level = rng.choice(LEVELS)
    pool = pools[level]
    valid_counts = [count for count in item_counts if count <= len(pool)]
    if not valid_counts:
        raise ValueError(f"Pool for level {level} is too small ({len(pool)} items).")

    setting = rng.choice(SETTINGS)
    tone = rng.choice(TONES)
    decks = rng.sample(DECK_NAMES, k=rng.choice([1, 2]))

    for _ in range(120):
        count = rng.choice(valid_counts)
        sampled = rng.sample(pool, k=count)
        seen: set[str] = set()
        terms: list[dict[str, Any]] = []

        for item in sampled:
            key = item["term"].lower()
            if key in seen:
                continue
            seen.add(key)

            keep_def = item.get("definition") and rng.random() > drop_definition_rate
            definition = (
                str(item["definition"]).split(";")[0].split(".")[0].strip()[:45]
                if keep_def
                else None
            )
            terms.append({"term": item["term"], "definition": definition, "source": item["source"]})

        if len(terms) < count:
            continue

        signature = tuple(sorted(term["term"].lower() for term in terms))
        if signature not in used_sets:
            used_sets.add(signature)
            return {
                "id": blueprint_id,
                "task": TASK_COURSE_GEN,
                "level": level,
                "setting": setting,
                "tone": tone,
                "decks": decks,
                "itemCount": count,
                "terms": terms,
            }

    raise RuntimeError(f"Could not generate unique course_gen blueprint {blueprint_id}")


def make_speaking_blueprint(
    rng: random.Random,
    blueprint_id: str,
    used_keys: set[tuple[str, float, str]] | None = None,
    avoid_keys: set[tuple[str, float, str]] | None = None,
    require_unique: bool = False,
) -> dict[str, Any]:
    for _ in range(200):
        topic, question = rng.choice(SPEAKING_TOPICS)
        band, words, flaw = rng.choice(FLAW_PROFILES)
        key = (topic, band, flaw)

        if avoid_keys is not None and key in avoid_keys:
            continue
        if require_unique and used_keys is not None and key in used_keys:
            continue

        if used_keys is not None:
            used_keys.add(key)

        return {
            "id": blueprint_id,
            "task": TASK_FREE_SPEAK_EVAL,
            "topicTitle": topic,
            "question": question,
            "targetBand": band,
            "targetWords": max(14, words + rng.randint(-8, 8)),
            "flawProfile": flaw,
        }

    raise RuntimeError(
        f"Could not generate non-overlapping free_speak_eval blueprint {blueprint_id}"
    )


def make_phrase_blueprint(
    rng: random.Random,
    blueprint_id: str,
    pools: dict[str, list[dict[str, Any]]],
    used_keys: set[tuple[str, str]],
) -> dict[str, Any]:
    for _ in range(200):
        item = rng.choice(pools["phrases"])
        case_type = rng.choice(PHRASE_CASES)
        key = (item["term"].lower(), case_type)
        if key in used_keys:
            continue

        used_keys.add(key)
        return {
            "id": blueprint_id,
            "task": TASK_PHRASE_COACH,
            "targetTerm": item["term"],
            "setting": rng.choice(SETTINGS),
            "caseType": case_type,
        }

    raise RuntimeError(f"Could not generate unique phrase_coach blueprint {blueprint_id}")


def build_split(
    rng: random.Random,
    prefix: str,
    width: int,
    pools: dict[str, list[dict[str, Any]]],
    used_term_sets: set[tuple[str, ...]],
    used_phrase_keys: set[tuple[str, str]],
    course_count: int,
    speaking_count: int,
    phrase_count: int,
    drop_definition_rate: float,
    item_counts: tuple[int, ...],
    used_eval_keys: set[tuple[str, float, str]] | None = None,
    avoid_eval_keys: set[tuple[str, float, str]] | None = None,
    require_unique_eval: bool = False,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for index in range(1, course_count + 1):
        rows.append(
            make_course_blueprint(
                rng,
                f"{prefix}-cg-{index:0{width}d}",
                pools,
                used_term_sets,
                drop_definition_rate,
                item_counts,
            )
        )

    for index in range(1, speaking_count + 1):
        rows.append(
            make_speaking_blueprint(
                rng,
                f"{prefix}-fs-{index:0{width}d}",
                used_keys=used_eval_keys,
                avoid_keys=avoid_eval_keys,
                require_unique=require_unique_eval,
            )
        )

    for index in range(1, phrase_count + 1):
        rows.append(
            make_phrase_blueprint(
                rng,
                f"{prefix}-pc-{index:0{width}d}",
                pools,
                used_phrase_keys,
            )
        )

    return rows


def build_blueprints(
    vocab_path: Path,
    phrases_path: Path,
    seed: int = DEFAULT_SEED,
    eval_course: int = 80,
    eval_speaking: int = 80,
    eval_phrase: int = 40,
    pilot_course: int = 16,
    pilot_speaking: int = 16,
    pilot_phrase: int = 8,
    train_course: int = 2000,
    train_speaking: int = 1750,
    train_phrase: int = 750,
    drop_definition_rate: float = 0.35,
    item_counts: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 10),
) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    pools = load_seed_pools(vocab_path, phrases_path)
    used_term_sets: set[tuple[str, ...]] = set()
    used_eval_keys: set[tuple[str, float, str]] = set()
    used_phrase_keys: set[tuple[str, str]] = set()

    eval_rows = build_split(
        rng,
        "eval",
        3,
        pools,
        used_term_sets,
        used_phrase_keys,
        eval_course,
        eval_speaking,
        eval_phrase,
        drop_definition_rate,
        item_counts,
        used_eval_keys=used_eval_keys,
        require_unique_eval=True,
    )
    pilot_rows = build_split(
        rng,
        "pilot",
        2,
        pools,
        used_term_sets,
        used_phrase_keys,
        pilot_course,
        pilot_speaking,
        pilot_phrase,
        drop_definition_rate,
        item_counts,
        avoid_eval_keys=used_eval_keys,
    )
    train_rows = build_split(
        rng,
        "train",
        4,
        pools,
        used_term_sets,
        used_phrase_keys,
        train_course,
        train_speaking,
        train_phrase,
        drop_definition_rate,
        item_counts,
        avoid_eval_keys=used_eval_keys,
    )

    return {"eval": eval_rows, "pilot": pilot_rows, "train": train_rows}


def write_blueprints(splits: dict[str, list[dict[str, Any]]], output_dir: Path) -> dict[str, Path]:
    return {
        split: write_jsonl(output_dir / f"{split}_blueprints_{len(rows)}.jsonl", rows)
        for split, rows in splits.items()
    }
