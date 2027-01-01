---
license: apache-2.0
library_name: litert-lm
pipeline_tag: text-generation
language:
  - en
base_model:
  - Qwen/Qwen3-0.6B
  - Qwen/Qwen3-1.7B
tags:
  - qwen3
  - litert
  - litert-lm
  - on-device
  - mobile
  - english-learning
  - esl
  - ielts
  - int4
---

# Qwen3 English Coach

Qwen3 English Coach provides two INT4 LiteRT-LM models for offline spoken-English
feedback. The project source contains the training and export pipeline and the
held-out evaluation data. The prompts request plain-text responses with thinking
mode disabled (`/no_think` and `enable_thinking=False`).

## Model Files

Model release `v1.0` was published on January 1, 2027.
[Browse the versioned model files](https://huggingface.co/mohrezal/qwen3-english-coach-litert/tree/v1.0).

| File | Base Model | Quantization | Cache | Size | SHA-256 | Recommended RAM |
|---|---|---|---:|---:|---|---:|
| [`qwen3-0.6b-english-coach-int4.litertlm`](https://huggingface.co/mohrezal/qwen3-english-coach-litert/blob/v1.0/qwen3-0.6b-english-coach-int4.litertlm) | `Qwen/Qwen3-0.6B` | `dynamic_wi4b32_afp32` (INT4 block-32 weights, FP32 activations) | 4096 | 343,670,784 bytes (~328 MiB) | `b6f223d3e3c66201892c870a07d48f396133a77b6d2de9dc5f0aa22de271dd9e` | 4 GB+ |
| [`qwen3-1.7b-english-coach-int4.litertlm`](https://huggingface.co/mohrezal/qwen3-english-coach-litert/blob/v1.0/qwen3-1.7b-english-coach-int4.litertlm) | `Qwen/Qwen3-1.7B` | `dynamic_wi4b32_afp32` (INT4 block-32 weights, FP32 activations) | 4096 | 976,404,480 bytes (~931 MiB) | `8f89636efa2f6fbd13f4f1f3036b0d46a3fd518a6f77ba4d675d43e3964a4111` | 6–8 GB+ |

### Download via CLI

```bash
# Download the 0.6B (Lite) model
hf download mohrezal/qwen3-english-coach-litert qwen3-0.6b-english-coach-int4.litertlm --revision v1.0 --local-dir .

# Download the 1.7B (Standard) model
hf download mohrezal/qwen3-english-coach-litert qwen3-1.7b-english-coach-int4.litertlm --revision v1.0 --local-dir .
```

Compare the downloaded file with the SHA-256 in the table using
`shasum -a 256 <file>` on macOS or `sha256sum <file>` on Linux.

### Try a Model on Android

1. Install Google AI Edge Gallery on your phone.
   [Google AI Edge Gallery](https://github.com/google-ai-edge/gallery).
2. Save one `.litertlm` file from the `v1.0` release to your phone's Downloads
   folder. Start with `0.6B` for the smaller download.
3. In Gallery, tap **+**, choose the local file, and import it as a text model.
   Open the imported model and try a [prompt template](#prompt-templates).
   [Google's local model import guide](https://github.com/google-ai-edge/gallery/wiki/6.-Importing-Local-Models-%28optional%29).

Compatibility and available inference settings depend on the device, Gallery
version, and runtime backend.

### Recommended Inference Settings

- **Thinking mode:** Disabled (`enable_thinking=False` and append `/no_think` as shown in the templates below)
- **Temperature:** `0.0–0.3` for general use. The benchmark uses greedy decoding.
- **Max new tokens:** `256–320`

## Tasks

The models support three tasks.

- `course_gen`: writes one short everyday spoken sentence for each vocabulary item
- `free_speak_eval`: grades a spoken transcript with whole-number grammar and vocabulary scores, one short summary sentence, and up to four text fixes
- `phrase_coach`: checks if a learner used a target phrase correctly and writes one better spoken sentence

## How the Pipeline Works

The code runs in five steps.

1. `blueprints.py` creates separate `eval`, `pilot`, and `train` plans from vocabulary and phrase lists.
2. `sanitizer.py` replaces bad words while keeping train and eval splits separate.
3. `curate.py` sends prompts to Gemini or an OpenAI-compatible API in small saved batches. When a row fails checks, the errors go back into the prompt for a retry.
4. `validator.py` checks every row with fixed rules. It checks verb forms, separable phrasal verbs, copied definitions, exact transcript quotes, score distance, banned praise, and overlap between splits.
5. `train.py` runs QLoRA training with Unsloth, merges the weights to 16-bit format, and exports a quantized `.litertlm` file with a SHA-256 manifest.

## Tools

- Python 3.12 and `uv`
- Python standard library for validation, data curation, evaluation, and the CLI
- Unsloth, TRL, PEFT, Datasets, BitsAndBytes, and PyTorch (optional `train` extra)
- `litert-torch`, `ai-edge-litert`, and `ai-edge-quantizer` (optional `export` extra)
- Ruff and pytest (dev dependency group)
- GitHub Actions

## Dataset

The source checkout includes a held-out synthetic evaluation dataset generated
with DeepSeek. The exact checkpoint and generation date are unverified.

| Split | File | Rows | Tasks |
| --- | --- | ---: | --- |
| Eval | `data/eval.jsonl` | 200 | 80 `course_gen`, 80 `free_speak_eval`, 40 `phrase_coach` |

The file passes `english-coach validate data/eval.jsonl` with 200/200 valid rows.
The reported training run used 4,500 examples. To train from the source
checkout, supply a local `data/train.jsonl` file.

## Benchmark Results

The evaluation runs greedy decoding (`do_sample=False`, `enable_thinking=False`)
on the 200 held-out rows in `data/eval.jsonl`. Scores come from the checkpoints
before INT4 `.litertlm` export.

| Metric | Base 0.6B | Fine-tuned 0.6B | Change (0.6B) | Base 1.7B | Fine-tuned 1.7B | Change (1.7B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Parseable Schema | 24.5% (49/200) | 100.0% (200/200) | +75.5 pp | 74.5% (149/200) | 100.0% (200/200) | +25.5 pp |
| Strict Validator Pass | 0.0% (0/200) | 65.5% (131/200) | +65.5 pp | 5.5% (11/200) | 75.5% (151/200) | +70.0 pp |
| Sentence Gen (80) | 0.0% (0/80) | 77.5% (62/80) | +77.5 pp | 13.8% (11/80) | 76.2% (61/80) | +62.4 pp |
| Rubric Eval (80) | 0.0% (0/80) | 51.2% (41/80) | +51.2 pp | 0.0% (0/80) | 75.0% (60/80) | +75.0 pp |
| Phrase Coach (40) | 0.0% (0/40) | 70.0% (28/40) | +70.0 pp | 0.0% (0/40) | 75.0% (30/40) | +75.0 pp |
| Band MAE (lower is better) | 1.88 | 0.23 | -1.65 | 1.64 | 0.21 | -1.43 |

The `data/eval.jsonl` split is synthetic data from DeepSeek, so these numbers
measure format rules, text checks, and score match against the target rubric.
They do not measure official IELTS exam accuracy.

### Example Output (`Qwen3-1.7B`)

Target phrase: `get out`. Learner said: `"i want get out from this hotel early tomorrow"`.

Base model output:

```text
The learner used the target phrase "get out" too literally and awkwardly. Here's a natural spoken rewrite:

**"I want to leave the hotel early tomorrow."**
```

Fine-tuned model output:

```text
USED: NO
FEEDBACK: Get out means to leave a place, so say get out of the hotel rather than get out from it.
BETTER: I want to get out of the hotel early tomorrow morning.
```

## Prompt Templates

Use these exact system and user prompt structures (with `enable_thinking=False` / `/no_think`) for best schema adherence.

### 1. Everyday Spoken Sentence Generation

**System prompt:**
```text
You are an English teacher. Write one natural everyday spoken English sentence (6 to 10 words) for each vocabulary item. Never copy definitions.

Example:
Vocabulary:
- umbrella (meaning: rain shield)
- breakfast (meaning: morning meal)
Output:
TITLE: Rainy Morning Plans
1. Don't forget to grab your umbrella before heading outside.
2. We had warm toast and coffee for breakfast today.
```

**User prompt:**
```text
Decks: Daily Phrases
Write 3 natural everyday spoken English sentences, one for each item below. Do not repeat definitions.
Vocabulary:
- community (meaning: a group of people who share a common idea or)
- report
- week (meaning: a period of seven days, starts on Sunday and)
Output: /no_think
```

**Expected output:**
```text
TITLE: Talking About a Movie
1. The community in the movie really felt real.
2. I think the report on the film was interesting.
3. The movie lasted a whole week in theaters.
```

### 2. Spoken Transcript Rubric Evaluation

**System prompt:**
```text
You are a strict, realistic certified IELTS speaking examiner. Grade strictly against the official IELTS public band descriptors (Bands 4-8). Never flatter weak or short answers.
```

**User prompt:**
```text
Grade an English learner's spoken answer strictly using official IELTS Speaking Band Descriptors (Bands 4-8).
Prompt (Spending Money): "What is one thing you never regret spending extra money on?"
Measured facts: 23 words, 1 pauses, 2 fillers.
Transcript: "um i never regret spend extra money on food because food very important and i like eat with friends it make me happy"
Rubric anchors:
- GRA (Grammatical Range & Accuracy): 4=basic forms, frequent errors; 5=simple forms accurate, complex structures rare/erroneous; 6=mix of simple+complex with frequent mistakes in complex forms; 7=complex structures with flexibility, frequently error-free; 8=wide range, majority error-free.
- LR (Lexical Resource): 4=basic personal words only; 5=limited flexibility, weak paraphrase; 6=enough breadth to speak at length despite slips; 7=flexible with some less-common/idiomatic collocations; 8=wide precise vocabulary and skilful paraphrase.
Output in this exact format:
GRA_BAND: <integer 4-9>
LR_BAND: <integer 4-9>
VERDICT: <one blunt coaching sentence naming the exact grammar or vocabulary gap to fix next>
UPGRADES:
CATEGORY | ORIGINAL -> IMPROVED | SHORT REASON
Rules: In VERDICT and SHORT REASON, write plain coaching English — never mention IELTS, band numbers, or numeric scores. Prioritize real grammar errors (tense, articles, prepositions, agreement) first, then vague words, then awkward flow. Do not flatter short or repetitive answers. CATEGORY must be Grammar, Word Choice, or Natural Flow. Keep IMPROVED under 14 spoken words. Give up to 4 upgrades.
/no_think
```

**Expected output:**
```text
GRA_BAND: 4
LR_BAND: 4
VERDICT: Your next step is to add missing articles and use the correct verb form after regret.
UPGRADES:
Grammar | i never regret spend extra money -> i never regret spending extra money | Regret takes a gerund, not a bare infinitive.
Grammar | food very important -> food is very important | A clause needs a subject and verb, so add is.
```

### 3. Phrase Usage Coaching

**System prompt:**
```text
You are a concise spoken English coach. Judge whether the learner used the target phrase naturally and give one crisp spoken rewrite.
```

**User prompt:**
```text
Target phrase: get out
Partner said: "Good morning, how can I help you at the front desk?"
Learner said: "i want get out from this hotel early tomorrow"
Output: /no_think
```

**Expected output:**
```text
USED: NO
FEEDBACK: Get out means to leave a place, so say get out of the hotel rather than get out from it.
BETTER: I want to get out of the hotel early tomorrow morning.
```

## Project Structure

```text
qwen3-english-coach-litert/
|-- .github/
|   `-- workflows/
|       |-- ci.yml
|       `-- sync-hf.yml
|-- configs/
|   |-- qwen3_0.6b.json
|   `-- qwen3_1.7b.json
|-- data/
|   `-- eval.jsonl
|-- examples/
|   `-- seeds/
|       |-- core_vocab.json
|       `-- phrases.json
|-- hooks/
|   `-- pre-commit
|-- notebooks/
|   `-- train_and_export.ipynb
|-- src/
|   `-- english_coach/
|       |-- blueprints.py
|       |-- cli.py
|       |-- curate.py
|       |-- evaluate.py
|       |-- io.py
|       |-- lexicon.py
|       |-- prompts.py
|       |-- sanitizer.py
|       |-- train.py
|       `-- validator.py
|-- tests/
|-- LICENSE
`-- pyproject.toml
```

## Running the Source Project

From a source checkout, install the project and dev tools with `uv`:

```bash
uv sync --group dev
```

Check the evaluation dataset:

```bash
uv run english-coach validate data/eval.jsonl
```

Create and clean small test plans from the seed files:

```bash
uv run english-coach blueprints \
  --vocab examples/seeds/core_vocab.json \
  --phrases examples/seeds/phrases.json \
  --output-dir artifacts/blueprints \
  --eval-course 4 --eval-speaking 4 --eval-phrase 2 \
  --pilot-course 2 --pilot-speaking 2 --pilot-phrase 1 \
  --train-course 6 --train-speaking 4 --train-phrase 2

uv run english-coach sanitize \
  --train artifacts/blueprints/train_blueprints_12.jsonl \
  --eval artifacts/blueprints/eval_blueprints_10.jsonl \
  --vocab examples/seeds/core_vocab.json \
  --phrases examples/seeds/phrases.json
```

Generate rows with DeepSeek through an OpenAI-compatible API:

```bash
export OPENAI_API_KEY="your-api-key"
uv run english-coach curate \
  --blueprints artifacts/blueprints/train_blueprints_12.jsonl \
  --output-dir data/shards \
  --provider openrouter \
  --model deepseek/deepseek-chat
```

Compare two prediction files:

```bash
uv run english-coach compare base_preds.jsonl finetuned_preds.jsonl \
  --reference data/eval.jsonl \
  --baseline-label "Base 1.7B" \
  --tuned-label "Fine-tuned 1.7B"
```

## Training and Export

The reported run used rank-32 LoRA with alpha 64, three epochs, a cosine learning
rate schedule starting at `2e-4`, and a maximum sequence length of 1024. The
export merged the weights to 16-bit and used block-32 INT4 quantization with a
4096-token cache.

On Kaggle T4, open `notebooks/train_and_export.ipynb`, set `MODEL_PRESET` to
`"0.6b"` or `"1.7b"`, attach `data/train.jsonl` and `data/eval.jsonl`, and run
all cells.

On a local GPU machine:

```bash
uv sync --extra train --extra export
uv run english-coach train --config configs/qwen3_1.7b.json --train data/train.jsonl --eval data/eval.jsonl
uv run english-coach export --config configs/qwen3_1.7b.json --model merged_16bit_1.7b --output-dir artifacts/release
```

## Development

### Tests

```bash
uv run pytest -v
```

Without dev extras installed:

```bash
PYTHONPATH=src uv run --no-project --python 3.12 python -m unittest discover -s tests -v
```

### Lint and Format

```bash
uv run ruff check src tests
uv run ruff format --check src tests
```

### Pre-commit Hook

```bash
ln -sf ../../hooks/pre-commit .git/hooks/pre-commit
```

## Hugging Face Sync

The workflow in `.github/workflows/sync-hf.yml` runs on every push to `main`.
Add a write-scoped Hugging Face token as a GitHub Actions secret named
`HF_TOKEN` in the repository settings.

When `HF_TOKEN` is set, the workflow sends one commit to
`mohrezal/qwen3-english-coach-litert` with the root `README.md`,
`LICENSE`, `pyproject.toml`, `data/eval.jsonl`, `configs/`, `notebooks/`, and
`src/english_coach/`. Existing `.litertlm` model files on Hugging Face stay
untouched. When `HF_TOKEN` is not set, the workflow skips the upload and exits
cleanly.

## Limitations

The models support English. They can miss borderline grammar and usage issues
or paraphrase transcript excerpts. On-device latency and peak memory use vary
with the device, backend, and LiteRT-LM runtime version.

## License

The model bundles, code, and dataset use the Apache License 2.0. The rubric
scores are for practice only.
[Qwen3-0.6B base model](https://huggingface.co/Qwen/Qwen3-0.6B) ·
[Qwen3-1.7B base model](https://huggingface.co/Qwen/Qwen3-1.7B).
