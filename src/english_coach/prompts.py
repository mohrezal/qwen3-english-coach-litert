from __future__ import annotations

import re
from typing import Any

WHITESPACE_PATTERN = re.compile(r"\s+")

TASK_COURSE_GEN = "course_gen"
TASK_FREE_SPEAK_EVAL = "free_speak_eval"
TASK_PHRASE_COACH = "phrase_coach"

VALID_TASKS: tuple[str, ...] = (
    TASK_COURSE_GEN,
    TASK_FREE_SPEAK_EVAL,
    TASK_PHRASE_COACH,
)

COURSE_SYSTEM_PROMPT = (
    "You are an English teacher. Write one natural everyday spoken English sentence "
    "(6 to 10 words) for each vocabulary item. Never copy definitions.\n\n"
    "Example:\n"
    "Vocabulary:\n"
    "- umbrella (meaning: rain shield)\n"
    "- breakfast (meaning: morning meal)\n"
    "Output:\n"
    "TITLE: Rainy Morning Plans\n"
    "1. Don't forget to grab your umbrella before heading outside.\n"
    "2. We had warm toast and coffee for breakfast today."
)

FREE_SPEAK_SYSTEM_PROMPT = (
    "You are a strict, realistic certified IELTS speaking examiner. Grade strictly "
    "against the official IELTS public band descriptors (Bands 4-8). "
    "Never flatter weak or short answers."
)

PHRASE_COACH_SYSTEM_PROMPT = (
    "You are a concise spoken English coach. Judge whether the learner used the "
    "target phrase naturally and give one crisp spoken rewrite."
)

GENERATION_SYSTEM_INSTRUCTION = (
    "You are a strict, calm, and clear spoken-English teacher and senior speaking examiner "
    "generating high-quality structured JSON arrays for training data curation. Hold high "
    "standards honestly with zero hollow flattery or exclamation marks, yet sound warm, "
    "patient, and respectful — never cold, harsh, or scolding. Follow every formatting rule "
    "and schema strictly. Return ONLY one raw valid JSON array (no markdown fences, no commentary)."
)

SYSTEM_PROMPTS = {
    TASK_COURSE_GEN: COURSE_SYSTEM_PROMPT,
    TASK_FREE_SPEAK_EVAL: FREE_SPEAK_SYSTEM_PROMPT,
    TASK_PHRASE_COACH: PHRASE_COACH_SYSTEM_PROMPT,
}


def get_system_prompt(task: str) -> str:
    if task not in SYSTEM_PROMPTS:
        raise ValueError(f"Unknown task {task!r}; expected one of {VALID_TASKS}")

    return SYSTEM_PROMPTS[task]


def format_vocab_line(entry: dict[str, Any]) -> str:
    term = str(entry["term"]).strip()
    raw_definition = entry.get("definition")
    if not raw_definition:
        return f"- {term}"

    cleaned = WHITESPACE_PATTERN.sub(" ", str(raw_definition)).strip()
    short = cleaned.split(".", 1)[0].strip()[:45].strip()
    if not short:
        return f"- {term}"

    return f"- {term} (meaning: {short})"


def build_course_prompt(
    decks: list[str],
    terms: list[dict[str, Any]],
    enable_thinking: bool = False,
) -> str:
    deck_label = ", ".join(deck.strip() for deck in decks if deck and deck.strip())
    if not deck_label:
        deck_label = "Imported Deck"

    lines = [
        f"Decks: {deck_label}",
        f"Write {len(terms)} natural everyday spoken English sentences, one for each item below. Do not repeat definitions.",
        "Vocabulary:",
    ]
    for entry in terms:
        lines.append(format_vocab_line(entry))

    lines.append("Output:" if enable_thinking else "Output: /no_think")
    return "\n".join(lines)


def build_rubric_prompt(
    topic_title: str,
    question: str,
    transcript: str,
    word_count: int = 0,
    filler_count: int = 0,
    pause_count: int = 0,
) -> str:
    clean_transcript = WHITESPACE_PATTERN.sub(" ", transcript).strip()[:720]
    lines = [
        "Grade an English learner's spoken answer strictly using official IELTS Speaking Band Descriptors (Bands 4-8).",
        f'Prompt ({topic_title}): "{question}"',
    ]

    if word_count > 0:
        lines.append(f"Measured facts: {word_count} words, {pause_count} pauses, {filler_count} fillers.")

    lines.extend(
        [
            f'Transcript: "{clean_transcript}"',
            "Rubric anchors:",
            "- GRA (Grammatical Range & Accuracy): 4=basic forms, frequent errors; 5=simple forms accurate, complex structures rare/erroneous; 6=mix of simple+complex with frequent mistakes in complex forms; 7=complex structures with flexibility, frequently error-free; 8=wide range, majority error-free.",
            "- LR (Lexical Resource): 4=basic personal words only; 5=limited flexibility, weak paraphrase; 6=enough breadth to speak at length despite slips; 7=flexible with some less-common/idiomatic collocations; 8=wide precise vocabulary and skilful paraphrase.",
            "Output in this exact format:",
            "GRA_BAND: <integer 4-9>",
            "LR_BAND: <integer 4-9>",
            "VERDICT: <one blunt coaching sentence naming the exact grammar or vocabulary gap to fix next>",
            "UPGRADES:",
            "CATEGORY | ORIGINAL -> IMPROVED | SHORT REASON",
            "Rules: In VERDICT and SHORT REASON, write plain coaching English — never mention IELTS, band numbers, or numeric scores. Prioritize real grammar errors (tense, articles, prepositions, agreement) first, then vague words, then awkward flow. Do not flatter short or repetitive answers. CATEGORY must be Grammar, Word Choice, or Natural Flow. Keep IMPROVED under 14 spoken words. Give up to 4 upgrades.",
            "/no_think",
        ]
    )
    return "\n".join(lines)


def build_phrase_prompt(target_phrase: str, partner_line: str, learner_line: str) -> str:
    return "\n".join(
        [
            f"Target phrase: {target_phrase}",
            f'Partner said: "{partner_line}"',
            f'Learner said: "{learner_line}"',
            "Output: /no_think",
        ]
    )


def build_chat_row(
    row_id: str,
    task: str,
    user_message: str,
    assistant_message: str,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": row_id,
        "task": task,
        "meta": dict(meta or {}),
        "messages": [
            {"role": "system", "content": get_system_prompt(task)},
            {"role": "user", "content": user_message},
            {"role": "assistant", "content": assistant_message.strip()},
        ],
    }
