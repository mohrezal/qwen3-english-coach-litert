from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .io import read_jsonl
from .lexicon import (
    BANNED_FLATTERY,
    IRREGULAR_VERBS,
    SMART_CHARS,
    STOP_WORDS,
    VAGUE_REASONS,
)

ALLOWED_SPOKEN_PATTERN = re.compile(r"^[A-Za-z',.\?!\- ]+$")
BANNED_ABBREV_PATTERN = re.compile(
    r"\b(?:e\.g\.|i\.e\.|etc\.|a\.m\.|p\.m\.|mr\.|mrs\.|ms\.|dr\.)",
    re.IGNORECASE,
)
WORD_PATTERN = re.compile(r"[A-Za-z']+")
TITLE_PATTERN = re.compile(r"^TITLE:\s*(.+)$")
NUMBERED_PATTERN = re.compile(r"^(\d+)\.\s+(.+)$")
TRANSCRIPT_PATTERN = re.compile(r'Transcript:\s*"([^"]*)"')
VOCAB_PATTERN = re.compile(r"^-\s+(.+?)(?:\s+\(meaning:\s*(.+?)\))?$")
TARGET_PHRASE_PATTERN = re.compile(r"^Target phrase:\s*(.+)$", re.MULTILINE)
SCORE_LEAK_PATTERN = re.compile(r"\b(?:ielts|band\s+\d|\d\.\d/9|\d/9)\b", re.IGNORECASE)
GRA_PATTERN = re.compile(r"^GRA_BAND:\s*([4-9])$")
LR_PATTERN = re.compile(r"^LR_BAND:\s*([4-9])$")
VERDICT_PATTERN = re.compile(r"^VERDICT:\s*(.+)$")
USED_PATTERN = re.compile(r"^USED:\s*(YES|NO)$")
FEEDBACK_PATTERN = re.compile(r"^FEEDBACK:\s*(.+)$")
BETTER_PATTERN = re.compile(r"^BETTER:\s*(.+)$")

VALID_CATEGORIES = frozenset({"Grammar", "Word Choice", "Natural Flow"})


def count_words(text: str) -> int:
    return len(WORD_PATTERN.findall(text))


def normalize_text(text: str) -> str:
    stripped = re.sub(r"[^a-z0-9' ]+", "", text.lower())
    return re.sub(r"\s+", " ", stripped).strip()


def expand_word_forms(word: str) -> frozenset[str]:
    lower = word.lower()
    forms = set(IRREGULAR_VERBS.get(lower, ()))
    forms.update(
        {lower, f"{lower}s", f"{lower}es", f"{lower}ed", f"{lower}d", f"{lower}ing", f"{lower}ies"}
    )

    if lower.endswith("e") and len(lower) > 2:
        forms.add(f"{lower[:-1]}ing")
        forms.add(f"{lower[:-1]}ed")

    if lower.endswith("y") and len(lower) > 2:
        forms.add(f"{lower[:-1]}ies")
        forms.add(f"{lower[:-1]}ied")

    if len(lower) >= 3 and lower[-1] not in "aeiouwxy" and lower[-2] in "aeiou":
        forms.add(f"{lower}{lower[-1]}ed")
        forms.add(f"{lower}{lower[-1]}ing")

    return frozenset(forms)


def contains_target_term(term: str, sentence: str) -> bool:
    term_tokens = [token.lower().strip("'") for token in WORD_PATTERN.findall(term)]
    sentence_tokens = [token.lower().strip("'") for token in WORD_PATTERN.findall(sentence)]
    if not term_tokens or len(sentence_tokens) < len(term_tokens):
        return False

    first_forms = expand_word_forms(term_tokens[0])
    rest = term_tokens[1:]
    total = len(sentence_tokens)

    for index, token in enumerate(sentence_tokens):
        if token not in first_forms:
            continue
        if not rest:
            return True
        for gap in (0, 1, 2):
            start = index + 1 + gap
            if start + len(rest) <= total and sentence_tokens[start : start + len(rest)] == rest:
                return True

    return False


def is_definition_copied(definition: str | None, sentence: str, threshold: float = 0.75) -> bool:
    if not definition:
        return False

    def_words = {
        word.lower()
        for word in WORD_PATTERN.findall(definition)
        if len(word) >= 4 and word.lower() not in STOP_WORDS
    }
    if len(def_words) < 3:
        return False

    sentence_words = {word.lower() for word in WORD_PATTERN.findall(sentence)}
    overlap = len(def_words & sentence_words) / len(def_words)
    return overlap >= threshold


def parse_vocabulary_items(prompt: str) -> list[tuple[str, str | None]]:
    items: list[tuple[str, str | None]] = []
    in_vocab = False

    for raw_line in prompt.splitlines():
        line = raw_line.strip()
        if line == "Vocabulary:":
            in_vocab = True
            continue
        if not in_vocab:
            continue
        if line.startswith("Output"):
            break

        match = VOCAB_PATTERN.match(line)
        if match:
            definition = match.group(2).strip() if match.group(2) else None
            items.append((match.group(1).strip(), definition))

    return items


def extract_band_scores(assistant: str) -> tuple[int | None, int | None]:
    grammar = None
    lexical = None

    for raw_line in assistant.splitlines():
        line = raw_line.strip()
        gra_match = GRA_PATTERN.match(line)
        if gra_match and grammar is None:
            grammar = int(gra_match.group(1))
        lr_match = LR_PATTERN.match(line)
        if lr_match and lexical is None:
            lexical = int(lr_match.group(1))

    return grammar, lexical


def extract_course_sentences(row: dict[str, Any]) -> list[str]:
    if row.get("task") != "course_gen":
        return []

    messages = row.get("messages") or []
    if len(messages) < 3:
        return []

    lines = [
        line.strip() for line in str(messages[2].get("content", "")).splitlines() if line.strip()
    ]
    sentences: list[str] = []

    for line in lines[1:]:
        match = NUMBERED_PATTERN.match(line)
        if match:
            sentences.append(normalize_text(match.group(2)))

    return sentences


def has_valid_messages(row: dict[str, Any]) -> bool:
    messages = row.get("messages") or []
    roles = [message.get("role") for message in messages]
    return roles == ["system", "user", "assistant"]


def find_flattery(row_id: str, label: str, text: str) -> list[str]:
    lower = text.lower()
    return [
        f"{row_id}: {label} contains banned flattery {phrase!r}"
        for phrase in BANNED_FLATTERY
        if phrase in lower
    ]


def is_parseable_schema(row: dict[str, Any]) -> tuple[bool, list[str]]:
    row_id = str(row.get("id", "<missing-id>"))
    task = row.get("task")
    if not has_valid_messages(row):
        return False, [f"{row_id}: messages must be [system, user, assistant]"]

    user = str(row["messages"][1].get("content", ""))
    assistant = str(row["messages"][2].get("content", ""))
    lines = [line.strip() for line in assistant.splitlines() if line.strip()]

    if task == "course_gen":
        if not parse_vocabulary_items(user):
            return False, [f"{row_id}: could not parse Vocabulary items"]
        if not lines or not re.match(r"^TITLE:\s*\S+", lines[0]):
            return False, [f"{row_id}: missing TITLE: line"]
        if not any(NUMBERED_PATTERN.match(line) for line in lines[1:]):
            return False, [f"{row_id}: missing numbered sentence lines"]
        return True, []

    if task == "free_speak_eval":
        errors: list[str] = []
        gra_ok = len(re.findall(r"GRA_BAND:", assistant)) == 1 and bool(
            re.search(r"^GRA_BAND:\s*[4-9]\s*$", assistant, re.MULTILINE)
        )
        lr_ok = len(re.findall(r"LR_BAND:", assistant)) == 1 and bool(
            re.search(r"^LR_BAND:\s*[4-9]\s*$", assistant, re.MULTILINE)
        )
        if not gra_ok:
            errors.append(f"{row_id}: expected exactly one integer GRA_BAND (4-9)")
        if not lr_ok:
            errors.append(f"{row_id}: expected exactly one integer LR_BAND (4-9)")
        if "VERDICT:" not in assistant:
            errors.append(f"{row_id}: missing VERDICT:")
        if "UPGRADES:" not in assistant:
            errors.append(f"{row_id}: missing UPGRADES:")
        if not any("|" in line and "->" in line for line in lines):
            errors.append(f"{row_id}: missing pipe/arrow upgrade line")
        return not errors, errors

    if task == "phrase_coach":
        has_used = bool(re.search(r"^USED:\s*(YES|NO)\s*$", assistant, re.MULTILINE))
        has_feedback = bool(re.search(r"^FEEDBACK:\s*\S+", assistant, re.MULTILINE))
        has_better = bool(re.search(r"^BETTER:\s*\S+", assistant, re.MULTILINE))
        if has_used and has_feedback and has_better:
            return True, []
        return False, [f"{row_id}: phrase_coach requires USED:, FEEDBACK:, BETTER:"]

    return False, [f"{row_id}: unknown task {task!r}"]


def validate_course_gen(
    row_id: str,
    user: str,
    assistant: str,
    existing_sentences: frozenset[str],
) -> list[str]:
    vocab = parse_vocabulary_items(user)
    if not vocab:
        return [f"{row_id}: could not parse Vocabulary items from user prompt"]

    lines = [line.strip() for line in assistant.splitlines() if line.strip()]
    if not lines:
        return [f"{row_id}: empty assistant output"]

    title_match = TITLE_PATTERN.match(lines[0])
    if not title_match:
        return [f"{row_id}: first line must start with 'TITLE: ', got {lines[0]!r}"]

    errors: list[str] = []
    title = title_match.group(1).strip()
    is_quoted = len(title) >= 2 and title[0] in "\"'" and title[-1] in "\"'"
    if title.endswith((".", "!", "?")) or is_quoted:
        errors.append(
            f"{row_id}: TITLE must not end with punctuation or be wrapped in quotes: {title!r}"
        )

    title_words = count_words(title)
    if not (2 <= title_words <= 8):
        errors.append(f"{row_id}: TITLE word count {title_words} outside [2, 8]: {title!r}")

    item_lines = lines[1:]
    if len(item_lines) != len(vocab):
        errors.append(f"{row_id}: expected {len(vocab)} numbered lines, got {len(item_lines)}")
        return errors

    seen = set(existing_sentences)
    for index, (line, (term, definition)) in enumerate(
        zip(item_lines, vocab, strict=True), start=1
    ):
        match = NUMBERED_PATTERN.match(line)
        if not match or int(match.group(1)) != index:
            errors.append(f"{row_id}: line {index} must begin with '{index}. ', got {line!r}")
            continue

        sentence = match.group(2).strip()
        if not ALLOWED_SPOKEN_PATTERN.match(sentence):
            errors.append(f"{row_id}: line {index} has disallowed chars: {sentence!r}")
        if BANNED_ABBREV_PATTERN.search(sentence):
            errors.append(f"{row_id}: line {index} has banned abbreviation: {sentence!r}")

        words = count_words(sentence)
        if not (6 <= words <= 12):
            errors.append(
                f"{row_id}: line {index} word count {words} outside [6, 12]: {sentence!r}"
            )
        if not contains_target_term(term, sentence):
            errors.append(f"{row_id}: line {index} missing target term {term!r}: {sentence!r}")
        if is_definition_copied(definition, sentence):
            errors.append(
                f"{row_id}: line {index} appears to copy definition {definition!r}: {sentence!r}"
            )

        normalized = normalize_text(sentence)
        if normalized in seen:
            errors.append(f"{row_id}: duplicate sentence across dataset: {sentence!r}")
        seen.add(normalized)

    return errors


def validate_upgrade_line(
    row_id: str,
    index: int,
    line: str,
    norm_transcript: str,
) -> list[str]:
    parts = [part.strip() for part in line.split("|")]
    if len(parts) != 3 or "->" not in parts[1]:
        return [f"{row_id}: upgrade {index} malformed: {line!r}"]

    errors: list[str] = []
    category, change, reason = parts
    if category not in VALID_CATEGORIES:
        errors.append(f"{row_id}: upgrade {index} invalid category {category!r}")

    original, improved = (piece.strip() for piece in change.split("->", 1))
    norm_original = normalize_text(original)
    norm_improved = normalize_text(improved)

    if not norm_original or norm_original not in norm_transcript:
        errors.append(
            f"{row_id}: upgrade {index} ORIGINAL not verbatim in transcript: {original!r}"
        )
    if norm_original and norm_original == norm_improved:
        errors.append(
            f"{row_id}: upgrade {index} IMPROVED makes no change from ORIGINAL: {original!r}"
        )
    if not ALLOWED_SPOKEN_PATTERN.match(improved):
        errors.append(f"{row_id}: upgrade {index} IMPROVED has disallowed chars: {improved!r}")
    if count_words(improved) > 14:
        errors.append(f"{row_id}: upgrade {index} IMPROVED exceeds 14 words: {improved!r}")

    if "!" in reason:
        errors.append(f"{row_id}: upgrade {index} SHORT REASON must stay calm (no '!'): {reason!r}")

    reason_words = count_words(reason)
    if reason_words < 3 or len(reason) > 110:
        errors.append(
            f"{row_id}: upgrade {index} SHORT REASON length out of range "
            f"({reason_words}w, {len(reason)}ch): {reason!r}"
        )
    if normalize_text(reason) in VAGUE_REASONS:
        errors.append(f"{row_id}: upgrade {index} SHORT REASON is too vague: {reason!r}")
    if SCORE_LEAK_PATTERN.search(reason):
        errors.append(f"{row_id}: upgrade {index} SHORT REASON leaks IELTS/band/score: {reason!r}")

    errors.extend(find_flattery(row_id, f"upgrade {index} SHORT REASON", reason))
    return errors


def validate_free_speak(
    row_id: str,
    user: str,
    assistant: str,
    meta: dict[str, Any],
) -> list[str]:
    transcript_match = TRANSCRIPT_PATTERN.search(user)
    if not transcript_match:
        return [f"{row_id}: missing Transcript in user prompt"]

    norm_transcript = normalize_text(transcript_match.group(1))
    lines = [line.strip() for line in assistant.splitlines() if line.strip()]
    grammar, lexical = extract_band_scores(assistant)
    target_band = meta.get("targetBand")
    errors: list[str] = []

    if grammar is None or lexical is None:
        errors.append(f"{row_id}: missing integer GRA_BAND (4-9) or LR_BAND (4-9)")
    elif isinstance(target_band, (int, float)):
        average = (grammar + lexical) / 2.0
        if abs(average - target_band) > 1.5:
            errors.append(
                f"{row_id}: band avg {average:.1f} drifts >1.5 from targetBand {target_band}"
            )

    verdict_match = next((m for line in lines if (m := VERDICT_PATTERN.match(line))), None)
    if not verdict_match:
        errors.append(f"{row_id}: missing VERDICT:")
    else:
        verdict = verdict_match.group(1).strip()
        if len(verdict) > 180:
            errors.append(f"{row_id}: VERDICT exceeds 180 chars ({len(verdict)})")
        if "!" in verdict:
            errors.append(f"{row_id}: VERDICT must stay calm (no '!'): {verdict!r}")
        if SCORE_LEAK_PATTERN.search(verdict):
            errors.append(f"{row_id}: VERDICT leaks IELTS/band/score: {verdict!r}")
        errors.extend(find_flattery(row_id, "VERDICT", verdict))

    upgrades_index = next((i for i, line in enumerate(lines) if line == "UPGRADES:"), None)
    if upgrades_index is None:
        errors.append(f"{row_id}: missing UPGRADES: header")
        return errors

    upgrade_lines = lines[upgrades_index + 1 :]
    if not (1 <= len(upgrade_lines) <= 4):
        errors.append(f"{row_id}: UPGRADES must have 1..4 entries, got {len(upgrade_lines)}")
        return errors

    if isinstance(target_band, (int, float)) and target_band <= 6.0 and len(upgrade_lines) < 2:
        errors.append(
            f"{row_id}: targetBand {target_band} requires at least 2 UPGRADES, got {len(upgrade_lines)}"
        )

    for index, line in enumerate(upgrade_lines, start=1):
        errors.extend(validate_upgrade_line(row_id, index, line, norm_transcript))

    return errors


def validate_phrase_coach(
    row_id: str,
    user: str,
    assistant: str,
    meta: dict[str, Any],
) -> list[str]:
    target_match = TARGET_PHRASE_PATTERN.search(user)
    if not target_match:
        return [f"{row_id}: missing Target phrase in user prompt"]

    target = target_match.group(1).strip()
    lines = [line.strip() for line in assistant.splitlines() if line.strip()]
    used_match = next((m for line in lines if (m := USED_PATTERN.match(line))), None)
    feedback_match = next((m for line in lines if (m := FEEDBACK_PATTERN.match(line))), None)
    better_match = next((m for line in lines if (m := BETTER_PATTERN.match(line))), None)
    if not used_match or not feedback_match or not better_match:
        return [f"{row_id}: phrase_coach requires USED:, FEEDBACK:, BETTER:"]

    errors: list[str] = []
    used = used_match.group(1)
    case_type = meta.get("caseType")
    if case_type == "natural_correct" and used != "YES":
        errors.append(f"{row_id}: caseType 'natural_correct' requires USED: YES, got {used}")
    elif case_type in {"awkward_grammar", "wrong_meaning", "missing_phrase"} and used != "NO":
        errors.append(f"{row_id}: caseType {case_type!r} requires USED: NO, got {used}")

    feedback = feedback_match.group(1).strip()
    if len(feedback) > 160:
        errors.append(f"{row_id}: FEEDBACK exceeds 160 chars ({len(feedback)})")
    if "!" in feedback:
        errors.append(f"{row_id}: FEEDBACK must stay calm (no '!'): {feedback!r}")
    errors.extend(find_flattery(row_id, "FEEDBACK", feedback))

    better = better_match.group(1).strip()
    if not ALLOWED_SPOKEN_PATTERN.match(better):
        errors.append(f"{row_id}: BETTER has disallowed chars: {better!r}")

    better_words = count_words(better)
    if not (6 <= better_words <= 14):
        errors.append(f"{row_id}: BETTER word count {better_words} outside [6, 14]: {better!r}")
    if not contains_target_term(target, better):
        errors.append(f"{row_id}: BETTER missing target phrase {target!r}: {better!r}")

    return errors


def validate_row(
    row: dict[str, Any],
    existing_sentences: frozenset[str] | set[str] = frozenset(),
    existing_ids: frozenset[str] | set[str] = frozenset(),
) -> list[str]:
    row_id = str(row.get("id", "<missing-id>"))
    errors: list[str] = []

    if row_id in existing_ids:
        errors.append(f"{row_id}: duplicate id")

    if not has_valid_messages(row):
        errors.append(f"{row_id}: messages must be [system, user, assistant]")
        return errors

    user = str(row["messages"][1].get("content", ""))
    assistant = str(row["messages"][2].get("content", ""))
    meta = row.get("meta") or {}
    task = row.get("task")

    if "<think>" in assistant.lower() or "</think>" in assistant.lower():
        errors.append(f"{row_id}: assistant contains forbidden <think> block")
    if "```" in assistant or "**" in assistant or "__" in assistant:
        errors.append(f"{row_id}: assistant contains markdown fences or bold/underline markers")
    if any(char in assistant for char in SMART_CHARS):
        errors.append(f"{row_id}: assistant contains smart quotes or long dashes")

    if task == "course_gen":
        errors.extend(validate_course_gen(row_id, user, assistant, frozenset(existing_sentences)))
    elif task == "free_speak_eval":
        errors.extend(validate_free_speak(row_id, user, assistant, meta))
    elif task == "phrase_coach":
        errors.extend(validate_phrase_coach(row_id, user, assistant, meta))
    else:
        errors.append(f"{row_id}: unknown task {task!r}")

    return errors


def validate_file(path: Path) -> dict[str, Any]:
    lines = path.read_text(encoding="utf-8").splitlines()
    seen_sentences: set[str] = set()
    seen_ids: set[str] = set()
    errors: list[str] = []
    total = 0
    passed = 0

    for line_number, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue

        total += 1
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as error:
            errors.append(f"line {line_number}: invalid JSON ({error})")
            continue

        row_errors = validate_row(row, existing_sentences=seen_sentences, existing_ids=seen_ids)
        seen_ids.add(str(row.get("id", "<missing-id>")))
        seen_sentences.update(extract_course_sentences(row))
        if row_errors:
            errors.extend(row_errors)
        else:
            passed += 1

    return {
        "path": str(path),
        "total_rows": total,
        "passed_rows": passed,
        "errors": errors,
        "passed": not errors,
    }


def extract_course_signature(row: dict[str, Any]) -> tuple[str, ...] | None:
    if row.get("task") != "course_gen":
        return None

    messages = row.get("messages") or []
    if len(messages) >= 2:
        items = parse_vocabulary_items(str(messages[1].get("content", "")))
        if items:
            return tuple(sorted(term.lower() for term, _ in items))

    terms = row.get("terms") or []
    if terms:
        return tuple(sorted(str(item["term"]).strip().lower() for item in terms))

    return None


def extract_transcript_key(row: dict[str, Any]) -> str | None:
    if row.get("task") != "free_speak_eval":
        return None

    messages = row.get("messages") or []
    if len(messages) < 2:
        return None

    match = TRANSCRIPT_PATTERN.search(str(messages[1].get("content", "")))
    return normalize_text(match.group(1)) if match else None


def extract_phrase_key(row: dict[str, Any]) -> tuple[str, str] | None:
    if row.get("task") != "phrase_coach":
        return None

    meta = row.get("meta") or {}
    target = meta.get("targetTerm") or row.get("targetTerm")
    case_type = meta.get("caseType") or row.get("caseType")
    if target and case_type:
        return (str(target).strip().lower(), str(case_type).strip().lower())

    return None


def find_split_leakage(train_path: Path, eval_path: Path) -> list[str]:
    train_rows = read_jsonl(train_path)
    train_ids = {str(row["id"]) for row in train_rows if row.get("id")}
    train_prompts = {
        normalize_text(str(row["messages"][1].get("content", "")))
        for row in train_rows
        if len(row.get("messages") or []) >= 2
    }
    train_course_sets = {
        sig for row in train_rows if (sig := extract_course_signature(row)) is not None
    }
    train_transcripts = {
        key for row in train_rows if (key := extract_transcript_key(row)) is not None
    }
    train_phrase_keys = {key for row in train_rows if (key := extract_phrase_key(row)) is not None}

    leaks: list[str] = []
    for row in read_jsonl(eval_path):
        row_id = str(row.get("id", "<missing-id>"))
        if row_id in train_ids:
            leaks.append(f"id overlap: {row_id}")

        messages = row.get("messages") or []
        if (
            len(messages) >= 2
            and normalize_text(str(messages[1].get("content", ""))) in train_prompts
        ):
            leaks.append(f"prompt overlap: {row_id}")

        course_sig = extract_course_signature(row)
        if course_sig and course_sig in train_course_sets:
            leaks.append(f"course_gen vocab-set overlap: {row_id}")

        transcript_key = extract_transcript_key(row)
        if transcript_key and transcript_key in train_transcripts:
            leaks.append(f"transcript overlap: {row_id}")

        phrase_key = extract_phrase_key(row)
        if phrase_key and phrase_key in train_phrase_keys:
            leaks.append(f"phrase_coach key overlap: {row_id} ({phrase_key[0]}, {phrase_key[1]})")

    return leaks
