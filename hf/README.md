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

# Qwen3 English Coach (LiteRT-LM INT4)

Compact, offline-capable English speaking coach models fine-tuned from **Qwen3-0.6B** and **Qwen3-1.7B** and exported as quantized `.litertlm` INT4 bundles.

The models handle everyday sentence drills, rubric-based transcript feedback,
and phrase-usage checks on-device. The prompts request plain-text responses with
thinking mode disabled (`/no_think` and `enable_thinking=False`).

## Release History

- **2027-01-01 (`v1.0`)** — The release adds this updated model card and an
  Android quickstart for both INT4 model files.
  [Versioned model card](https://huggingface.co/mohrezal/qwen3-english-coach-litert/tree/v1.0).

The original Hugging Face upload dates the public release of the model files.

---

## Model Files

| File | Base Model | Quantization | Cache | Size | SHA-256 | Recommended RAM |
|---|---|---|---:|---:|---|---:|
| `qwen3-0.6b-english-coach-int4.litertlm` | `Qwen/Qwen3-0.6B` | `dynamic_wi4b32_afp32` (INT4 block-32 weights, FP32 activations) | 4096 | 343,670,784 bytes (~328 MB) | `b6f223d3e3c66201892c870a07d48f396133a77b6d2de9dc5f0aa22de271dd9e` | 4 GB+ |
| `qwen3-1.7b-english-coach-int4.litertlm` | `Qwen/Qwen3-1.7B` | `dynamic_wi4b32_afp32` (INT4 block-32 weights, FP32 activations) | 4096 | 976,404,480 bytes (~931 MB) | `8f89636efa2f6fbd13f4f1f3036b0d46a3fd518a6f77ba4d675d43e3964a4111` | 6–8 GB+ |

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
   [Versioned model files](https://huggingface.co/mohrezal/qwen3-english-coach-litert/tree/v1.0).
3. In Gallery, tap **+**, choose the local file, and import it as a text model.
   Open the imported model and try a prompt from the templates below.
   [Google's local model import guide](https://github.com/google-ai-edge/gallery/wiki/6.-Importing-Local-Models-%28optional%29).

Compatibility and available inference settings depend on the device, Gallery
version, and runtime backend.

### Recommended Inference Settings

- **Thinking mode:** Disabled (`enable_thinking=False` and append `/no_think` as shown in the templates below)
- **Temperature:** `0.0–0.3` (low temperature keeps outputs strictly aligned with the plain-text schemas)
- **Max new tokens:** `256–320`

---

## Improvement Over Base Qwen3

Evaluated greedily (`do_sample=False`, `enable_thinking=False`) on a synthetic
200-row held-out split covering the three coaching tasks (80 sentence generation,
80 spoken rubric evaluation, 40 phrase usage coaching). DeepSeek generated the
evaluation rows. The exact DeepSeek checkpoint and generation date are unverified.

| Metric | Base `0.6B` | Fine-tuned `0.6B` | Δ (`0.6B`) | Base `1.7B` | Fine-tuned `1.7B` | Δ (`1.7B`) |
|---|---:|---:|---:|---:|---:|---:|
| **Parseable Schema** | 24.5% (49/200) | **100.0% (200/200)** | **+75.5 pp** | 74.5% (149/200) | **100.0% (200/200)** | **+25.5 pp** |
| **Strict Validator Pass** | 0.0% (0/200) | **65.5% (131/200)** | **+65.5 pp** | 5.5% (11/200) | **75.5% (151/200)** | **+70.0 pp** |
| Sentence Gen (80) | 0.0% (0/80) | **77.5% (62/80)** | **+77.5 pp** | 13.8% (11/80) | **76.2% (61/80)** | **+62.4 pp** |
| Rubric Eval (80) | 0.0% (0/80) | **51.2% (41/80)** | **+51.2 pp** | 0.0% (0/80) | **75.0% (60/80)** | **+75.0 pp** |
| Phrase Coach (40) | 0.0% (0/40) | **70.0% (28/40)** | **+70.0 pp** | 0.0% (0/40) | **75.0% (30/40)** | **+75.0 pp** |
| **Band MAE** *(lower is better)* | 1.88 | **0.23** | **-1.65** | 1.64 | **0.21** | **-1.43** |

- Scores were measured on the pre-quantization checkpoints with greedy decoding.
- Most remaining strict-validator misses on the fine-tuned `1.7B` model are natural word inflections (e.g., `"nation's"` for `nation`, `"genuinely"` for `genuine`) or a single word past a 12-word soft cap — with **0%** schema failures and **0%** markdown or thinking-tag leaks.

### Before vs After Example (`Qwen3-1.7B` Phrase Coaching)

**Input:**
- Target phrase: `get out`
- Partner said: `"Good morning, how can I help you at the front desk?"`
- Learner said: `"i want get out from this hotel early tomorrow"`

**Base `Qwen3-1.7B`:** *(ignores output schema, adds markdown bold, drops the target phrase)*
```text
The learner used the target phrase "get out" too literally and awkwardly. Here's a natural spoken rewrite:

**"I want to leave the hotel early tomorrow."**
```

**Fine-tuned `Qwen3-1.7B`:** *(exact schema, plain text, pinpoints the preposition error, keeps the target phrase)*
```text
USED: NO
FEEDBACK: Get out means to leave a place, so say get out of the hotel rather than get out from it.
BETTER: I want to get out of the hotel early tomorrow morning.
```

---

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

---

## Training & Export Summary

- **Method:** LoRA supervised fine-tuning (`r=32`, `alpha=64`, `lora_dropout=0.0`, applied to attention and MLP projections: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`)
- **Dataset:** Curated 4,500-example plain-text English coaching dataset across the three tasks above
- **Hyperparameters:** 3 epochs, cosine learning-rate schedule (`2e-4`), `max_seq_length=1024`, `enable_thinking=False`
- **Export:** Merged into 16-bit weights and converted with `litert_torch.cli export_hf` (`--quantization_recipe=dynamic_wi4b32_afp32`, `--cache_length=4096`, `--bundle_litert_lm=True`)

---

## Limitations

- These are compact `0.6B` and `1.7B` models; they may occasionally use an inflected form of a requested word, miss a borderline grammar or usage issue, or paraphrase rather than quote verbatim.
- Rubric outputs are practice guidance only and are **not** official IELTS scores or exam certification.
- English only (`en`).
- On-device latency and peak memory consumption vary by SoC, backend, and LiteRT-LM runtime version.

---

## Attribution & License

- Base models: [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) by Qwen.
- Licensed under the **Apache-2.0** license.
