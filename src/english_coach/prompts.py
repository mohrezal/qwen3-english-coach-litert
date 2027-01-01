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
        lines.append(
            f"Measured facts: {word_count} words, {pause_count} pauses, {filler_count} fillers."
        )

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


def build_course_generation_prompt(blueprint: dict[str, Any]) -> str:
    term_lines = []
    for index, term in enumerate(blueprint["terms"], start=1):
        definition = term.get("definition")
        if definition:
            term_lines.append(f"{index}. {term['term']} — hint: {definition}")
        else:
            term_lines.append(f"{index}. {term['term']}")

    return (
        "You are creating high-quality structured synthetic training data for an English speaking coach.\n"
        f"ID: {blueprint['id']} | Setting: {blueprint['setting']} | Target CEFR: {blueprint['level']} | Tone: {blueprint['tone']}\n"
        f"Write a calm, crisp 2-to-6-word TITLE (no trailing punctuation, no quotes) and exactly {len(blueprint['terms'])} "
        "numbered natural, idiomatic spoken American English sentences (6 to 10 words each), one per item in exact order.\n"
        "Hard rules:\n"
        "- Calm, warm, natural everyday speech: never stiff, textbook, dramatic, or definition-like.\n"
        "- Vary sentence openings: do not start more than 2 sentences in this lesson with the same word.\n"
        "- Use each target item naturally (standard verb inflections or 1-2 word separable object allowed).\n"
        "- Never repeat or paraphrase the meaning hint as a definition.\n"
        "- Use contractions (I'm, didn't, we'll, it's) when natural.\n"
        "- Spell out numbers; NO digits, slashes, abbreviations (e.g., etc., Mr., a.m.), smart quotes, or markdown.\n"
        "- Every sentence must end cleanly with '.', '?', or '!'.\n"
        "- Return ONLY strict JSON (no markdown fences) with exact keys:\n"
        f'{{"id": "{blueprint["id"]}", "assistantOutput": "TITLE: <2-6 words, no trailing punctuation>\\n1. <sentence>\\n..."}}\n\n'
        "Items:\n" + "\n".join(term_lines)
    )


def build_rubric_generation_prompt(blueprint: dict[str, Any]) -> str:
    target_band = blueprint["targetBand"]
    upgrade_range = "2 to 4" if target_band <= 6.0 else "1 to 3 precision"

    return (
        "You are a calm, strict senior speaking examiner creating high-quality synthetic training data "
        "for structured spoken-English rubric evaluation.\n"
        f'ID: {blueprint["id"]} | Topic ({blueprint["topicTitle"]}): "{blueprint["question"]}"\n'
        f"Target learner band: {target_band} | Target length: ~{blueprint['targetWords']} words\n"
        f"Error profile to inject realistically: {blueprint['flawProfile']}\n\n"
        "Step 1: Write a realistic raw UNPUNCTUATED lowercase ASR-style transcript (no periods/commas) "
        "plus realistic fillerCount and pauseCount.\n"
        "Step 2: Grade strictly and calmly using official public IELTS Speaking Descriptors (GRA & LR). "
        "Never inflate short, repetitive, or error-prone answers.\n"
        "Hard coaching rules:\n"
        "- Strict, calm, and kind tone: hold high standards honestly (never inflate scores or gloss over errors, "
        "never use hollow flattery or exclamation marks), yet always sound warm, patient, and respectful.\n"
        "- GRA_BAND and LR_BAND must be whole integers 4, 5, 6, 7, 8, or 9 (never decimals like 5.5 or 6.0).\n"
        "- VERDICT and SHORT REASON must NEVER contain 'IELTS', 'band', or numeric scores, and NEVER use praise "
        "like 'great job', 'solid attempt', 'almost there', or 'keep practicing'.\n"
        f"- Give {upgrade_range} upgrades ordered strictly: real grammar errors first (tense, articles, "
        "prepositions, agreement), then weak or vague word choice, then natural flow.\n"
        "- Every ORIGINAL quote inside UPGRADES must copy an exact substring verbatim from the transcript.\n"
        "- Every IMPROVED rewrite must genuinely change ORIGINAL and stay under 14 natural spoken words.\n"
        "- Every SHORT REASON must calmly explain the exact grammar rule or collocation in 4 to 14 words "
        "(never generic filler like 'more natural' or 'sounds better' alone).\n"
        "- No smart quotes, em dashes, or markdown.\n"
        "- Return ONLY strict JSON (no markdown fences) with exact keys:\n"
        f'{{"id": "{blueprint["id"]}", "transcript": "<unpunctuated lowercase transcript>", '
        '"wordCount": <int>, "fillerCount": <int>, "pauseCount": <int>, '
        '"assistantOutput": "GRA_BAND: <integer 4-9, NO decimals>\\nLR_BAND: <integer 4-9, NO decimals>\\n'
        "VERDICT: <one calm, honest sentence naming the exact next fix>\\nUPGRADES:\\n"
        '<Grammar|Word Choice|Natural Flow> | <verbatim original> -> <improved> | <4-14 word specific reason>"}\n'
    )


def build_phrase_generation_prompt(blueprint: dict[str, Any]) -> str:
    case_type = blueprint["caseType"]
    expected_used = "YES" if case_type == "natural_correct" else "NO"

    return (
        "You are a calm, strict spoken-English coach creating high-quality synthetic training data "
        "for natural phrase-usage feedback.\n"
        f"ID: {blueprint['id']} | Target phrase: {blueprint['targetTerm']} | Setting: {blueprint['setting']}\n"
        f"Case: {case_type} (natural_correct | awkward_grammar | wrong_meaning | missing_phrase)\n"
        "Step 1: Write a realistic 1-sentence partner prompt and a realistic learner spoken reply "
        f"(unpunctuated lowercase ASR style) matching Case='{case_type}'.\n"
        "Step 2: Produce strict, calm, and clear assistantOutput:\n"
        f"- USED MUST be '{expected_used}' (YES only for natural_correct; NO for awkward_grammar, wrong_meaning, or missing_phrase).\n"
        "- FEEDBACK: one warm, calm, clear sentence (<=150 chars, zero hollow flattery, zero exclamation marks) "
        "that explains the exact meaning, grammar, or usage rule.\n"
        "- BETTER: one crisp, natural 6-to-13-word spoken American English sentence using the target phrase naturally.\n"
        "- No smart quotes, em dashes, digits, abbreviations, or markdown.\n"
        "- Return ONLY strict JSON (no markdown fences) with exact keys:\n"
        f'{{"id": "{blueprint["id"]}", "partnerSetup": "<1 sentence>", '
        '"learnerSaid": "<unpunctuated lowercase reply>", '
        f'"assistantOutput": "USED: {expected_used}\\nFEEDBACK: <one calm, clear sentence>\\n'
        'BETTER: <6-13 word spoken sentence using target phrase>"}}'
    )


def build_generation_prompt(blueprint: dict[str, Any]) -> str:
    task = blueprint["task"]
    if task == TASK_COURSE_GEN:
        return build_course_generation_prompt(blueprint)
    if task == TASK_FREE_SPEAK_EVAL:
        return build_rubric_generation_prompt(blueprint)
    if task == TASK_PHRASE_COACH:
        return build_phrase_generation_prompt(blueprint)

    raise ValueError(f"Unknown task {task!r} for blueprint {blueprint.get('id')}")
