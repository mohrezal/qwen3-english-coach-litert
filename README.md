# Qwen3 English Coach

Qwen3 English Coach is a project to build an offline spoken-English coach
using the Qwen3-0.6B and Qwen3-1.7B base models. The prompts request plain-text
responses with thinking mode disabled (`/no_think` and `enable_thinking=False`).

## Tasks

The models support three tasks.

- `course_gen`: writes one short everyday spoken sentence for each vocabulary item
- `free_speak_eval`: grades a spoken transcript with whole-number grammar and vocabulary scores, one short summary sentence, and up to four text fixes
- `phrase_coach`: checks if a learner used a target phrase correctly and writes one better spoken sentence
