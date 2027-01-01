from __future__ import annotations

import copy
import json
import random
import re
from pathlib import Path
from typing import Any

from .prompts import TASK_COURSE_GEN, TASK_PHRASE_COACH

FLAGGED_TERM_PATTERN = re.compile(
    r"\b(?:fuck\w*|shit\w*|bitch\w*|asshole\w*|bastard\w*|cunt\w*|dick\w*|cock\w*|"
    r"pussy\w*|whore\w*|slut\w*|piss\w*|crap\w*|bollocks|arse\w*|wanker\w*|"
    r"motherfuck\w*|bullshit\w*)\b",
    re.IGNORECASE,
)


def collect_split_terms(rows: list[dict[str, Any]]) -> set[str]:
    terms: set[str] = set()
    for row in rows:
        for item in row.get("terms") or []:
            terms.add(str(item["term"]).strip().lower())
        if row.get("targetTerm"):
            terms.add(str(row["targetTerm"]).strip().lower())
    return terms


def load_clean_pools(vocab_path: Path, phrases_path: Path) -> dict[str, list[dict[str, Any]]]:
    raw_vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    raw_phrases = json.loads(phrases_path.read_text(encoding="utf-8"))

    vocab: list[dict[str, Any]] = []
    for item in raw_vocab:
        raw_term = item.get("term")
        if not isinstance(raw_term, str):
            continue
        term = raw_term.strip()
        if len(term) < 3 or not re.match(r"^[A-Za-z'-]+$", term):
            continue
        if FLAGGED_TERM_PATTERN.search(term):
            continue
        raw_def = item.get("definition")
        definition = (str(raw_def).strip()[:45] or None) if raw_def else None
        vocab.append(
            {
                "term": term,
                "definition": definition,
                "source": str(item.get("source", "core-vocab")),
            }
        )

    phrases: list[dict[str, Any]] = []
    for item in raw_phrases:
        raw_term = item.get("term")
        if not isinstance(raw_term, str):
            continue
        term = raw_term.strip()
        if not (2 <= len(term.split()) <= 5) or not re.match(r"^[A-Za-z' -]+$", term):
            continue
        if FLAGGED_TERM_PATTERN.search(term):
            continue
        phrases.append(
            {"term": term, "definition": None, "source": str(item.get("source", "phrases"))}
        )

    return {"vocab": vocab, "phrases": phrases}


def pick_replacement(
    pool_name: str,
    pools: dict[str, list[dict[str, Any]]],
    forbidden: set[str],
    row_terms: set[str],
    rng: random.Random,
    cursors: dict[str, int],
) -> dict[str, Any]:
    pool = pools.get(pool_name) or pools.get("vocab") or pools.get("phrases") or []
    if not pool:
        raise RuntimeError(f"Replacement pool {pool_name!r} is empty.")

    size = len(pool)
    start = cursors.get(pool_name, rng.randint(0, size - 1))
    for offset in range(size):
        index = (start + offset) % size
        candidate = pool[index]
        lower = candidate["term"].lower()
        if lower not in forbidden and lower not in row_terms:
            cursors[pool_name] = (index + 1) % size
            return dict(candidate)

    raise RuntimeError(f"Exhausted clean replacement pool for {pool_name!r}")


def sanitize_split(
    rows: list[dict[str, Any]],
    pools: dict[str, list[dict[str, Any]]],
    other_split_terms: set[str],
    seed: int,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]]]:
    rng = random.Random(seed)
    cursors = {
        name: (rng.randint(0, len(items) - 1) if items else 0) for name, items in pools.items()
    }
    sanitized = copy.deepcopy(rows)
    forbidden = other_split_terms | collect_split_terms(sanitized)
    changes: list[tuple[str, str, str]] = []

    for row in sanitized:
        task = row.get("task")
        if task == TASK_COURSE_GEN:
            terms = row.get("terms") or []
            row_terms = {str(item["term"]).strip().lower() for item in terms}
            for index, item in enumerate(terms):
                original = str(item["term"])
                if not FLAGGED_TERM_PATTERN.search(original):
                    continue
                pool_name = "phrases" if " " in original.strip() else "vocab"
                replacement = pick_replacement(pool_name, pools, forbidden, row_terms, rng, cursors)
                terms[index] = replacement
                row_terms.add(replacement["term"].lower())
                forbidden.add(replacement["term"].lower())
                changes.append((str(row["id"]), original, replacement["term"]))
        elif task == TASK_PHRASE_COACH:
            original = str(row.get("targetTerm", ""))
            if not original or not FLAGGED_TERM_PATTERN.search(original):
                continue
            replacement = pick_replacement("phrases", pools, forbidden, set(), rng, cursors)
            row["targetTerm"] = replacement["term"]
            forbidden.add(replacement["term"].lower())
            changes.append((str(row["id"]), original, replacement["term"]))

    return sanitized, changes


def count_flagged_terms(rows: list[dict[str, Any]]) -> int:
    total = 0
    for row in rows:
        for item in row.get("terms") or []:
            if FLAGGED_TERM_PATTERN.search(str(item["term"])):
                total += 1
        target = row.get("targetTerm")
        if target and FLAGGED_TERM_PATTERN.search(str(target)):
            total += 1
    return total


def sanitize_blueprints(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    pools: dict[str, list[dict[str, Any]]],
    seed: int = 202612,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    clean_train, train_changes = sanitize_split(
        train_rows, pools, collect_split_terms(eval_rows), seed
    )
    clean_eval, eval_changes = sanitize_split(
        eval_rows, pools, collect_split_terms(clean_train), seed + 1
    )

    train_flagged = count_flagged_terms(clean_train)
    eval_flagged = count_flagged_terms(clean_eval)
    id_overlap = len(
        {str(row["id"]) for row in clean_train} & {str(row["id"]) for row in clean_eval}
    )

    report = {
        "train_replacements": tuple(train_changes),
        "eval_replacements": tuple(eval_changes),
        "remaining_train_flagged": train_flagged,
        "remaining_eval_flagged": eval_flagged,
        "id_overlap": id_overlap,
        "clean": train_flagged == 0 and eval_flagged == 0 and id_overlap == 0,
    }
    return clean_train, clean_eval, report
