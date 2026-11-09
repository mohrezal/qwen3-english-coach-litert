from __future__ import annotations

import re
from typing import Any

NUMBERED_PATTERN = re.compile(r"^(\d+)\.\s+(.+)$")
VOCAB_PATTERN = re.compile(r"^-\s+(.+?)(?:\s+\(meaning:\s*(.+?)\))?$")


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


def has_valid_messages(row: dict[str, Any]) -> bool:
    messages = row.get("messages") or []
    roles = [message.get("role") for message in messages]
    return roles == ["system", "user", "assistant"]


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
