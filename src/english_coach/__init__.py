from .prompts import (
    COURSE_SYSTEM_PROMPT,
    FREE_SPEAK_SYSTEM_PROMPT,
    PHRASE_COACH_SYSTEM_PROMPT,
    TASK_COURSE_GEN,
    TASK_FREE_SPEAK_EVAL,
    TASK_PHRASE_COACH,
    VALID_TASKS,
    build_chat_row,
    build_course_prompt,
    build_phrase_prompt,
    build_rubric_prompt,
    get_system_prompt,
)

__version__ = "0.1.0"

__all__ = [
    "COURSE_SYSTEM_PROMPT",
    "FREE_SPEAK_SYSTEM_PROMPT",
    "PHRASE_COACH_SYSTEM_PROMPT",
    "TASK_COURSE_GEN",
    "TASK_FREE_SPEAK_EVAL",
    "TASK_PHRASE_COACH",
    "VALID_TASKS",
    "__version__",
    "build_chat_row",
    "build_course_prompt",
    "build_phrase_prompt",
    "build_rubric_prompt",
    "get_system_prompt",
]
