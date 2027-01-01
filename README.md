# Qwen3 English Coach

This repository contains the training and export pipeline and held-out
evaluation dataset for Qwen3 English Coach.
[Model files and Android quickstart on Hugging Face](https://huggingface.co/mohrezal/qwen3-english-coach-litert/tree/v1.0).

The `Qwen3-0.6B` and `Qwen3-1.7B` fine-tunes are designed to give spoken-English
feedback offline. The prompts request plain-text responses with thinking mode
disabled (`/no_think` and `enable_thinking=False`).

## Release History

- **2027-01-01 (`v1.0`)** — The release adds updated documentation and an
  Android quickstart for both INT4 model files.
  [Versioned model card](https://huggingface.co/mohrezal/qwen3-english-coach-litert/tree/v1.0).

The Hugging Face upload record dates the public release of the model files.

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

The repository includes a held-out synthetic evaluation dataset generated with
DeepSeek. The exact checkpoint and generation date are unverified.

| Split | File | Rows | Tasks |
| --- | --- | ---: | --- |
| Eval | `data/eval.jsonl` | 200 | 80 `course_gen`, 80 `free_speak_eval`, 40 `phrase_coach` |

The file passes `english-coach validate data/eval.jsonl` with 200/200 valid rows.
The training file (`data/train.jsonl`, 4,500 rows) is not included in the public
repository. Training requires creating or supplying a local `data/train.jsonl`
file.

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

### Published Model Files

[Download the `v1.0` model files](https://huggingface.co/mohrezal/qwen3-english-coach-litert/tree/v1.0).

| File | Base Model | Quantization | Size | SHA-256 | Recommended RAM |
| --- | --- | --- | ---: | --- | ---: |
| `qwen3-0.6b-english-coach-int4.litertlm` | `Qwen/Qwen3-0.6B` | `dynamic_wi4b32_afp32` | ~328 MB | `b6f223d3e3c66201892c870a07d48f396133a77b6d2de9dc5f0aa22de271dd9e` | 4 GB+ |
| `qwen3-1.7b-english-coach-int4.litertlm` | `Qwen/Qwen3-1.7B` | `dynamic_wi4b32_afp32` | ~931 MB | `8f89636efa2f6fbd13f4f1f3036b0d46a3fd518a6f77ba4d675d43e3964a4111` | 6-8 GB+ |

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
|-- hf/
|   `-- README.md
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

## How to Run

Install the project and dev tools with `uv`:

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
`mohrezal/qwen3-english-coach-litert` with `hf/README.md` (as `README.md`),
`LICENSE`, `pyproject.toml`, `data/eval.jsonl`, `configs/`, `notebooks/`, and
`src/english_coach/`. Existing `.litertlm` model files on Hugging Face stay
untouched. When `HF_TOKEN` is not set, the workflow skips the upload and exits
cleanly.

## License

The base models are `Qwen/Qwen3-0.6B` and `Qwen/Qwen3-1.7B` by Qwen. This code
and dataset use the Apache License 2.0. The rubric scores are for practice only
and are not official IELTS exam scores.
