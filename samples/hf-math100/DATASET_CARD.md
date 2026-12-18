---
pretty_name: Verified Math Reasoning Traces (100-Row Sample)
license: mit
language:
- en
task_categories:
- text-generation
tags:
- math
- reasoning
- chain-of-thought
- synthetic
- gsm8k
- math-dataset
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
  - split: train
    path: math_reasoning_sample_100.jsonl
---

# Verified Math Reasoning Traces: 100-Row Sample

*GSM8K and MATH problems with concise reasoning traces from gpt-oss-120b*

Ready-to-train math reasoning traces from `gpt-oss-120b`. Every row carries the reference answer next to the model's boxed final answer, and has already passed automated answer checking, truncation and repetition filters, and decontamination against a private evaluation set. This is a random sample of 100 rows from a larger verified set. The traces were collected for the targeted-SFT stage of a multi-stage training setup for small math-reasoning models.

## Format

One JSON object per line:

| field | description |
|---|---|
| `id` | source problem id, e.g. `gsm8k_123` or `math_algebra_45` |
| `subject` | `gsm8k`, or the MATH subject (algebra, geometry, number_theory, ...) |
| `question` | problem text followed by the exact instruction used during generation |
| `response` | `<think>…reasoning…</think>` followed by the final answer with `\boxed{}` |
| `answer` | the dataset's reference answer, used for verification |
| `completion_tokens` | tokens the model generated for this row (reasoning plus final answer) |
| `source` | `gpt-oss-120b/groq` |
| `effort` | the `reasoning_effort` setting used for generation (`low` for every row) |

The instruction appended to every question is: *"Solve the problem. Be rigorous but concise. Put your final answer within \boxed{}."* The reasoning was produced under it, so use the same suffix if you train on this data.

```python
from datasets import load_dataset
ds = load_dataset("ScalarPrime/math-reasoning-traces-100", split="train")
```

## What is already done for you

- **Verified and filtered:** every row's final answer was checked against the reference answer, and any row with truncation, repetition, non-English text, or chat-setup talk was removed. Every row here is a clean, ready-to-train pair.
- **Reference answer in every row** (`answer`), so you can re-run your own verification or build a reward from it.
- **Ready to filter:** `subject` and `completion_tokens` are included, so you can bucket by topic or length without recomputing.
- **One consistent format:** the same instruction on every question and the same `<think>…</think>` plus boxed-answer layout throughout.
- **Decontaminated and license-traced:** problems come from training splits only and were also checked against a private evaluation set; sources and licenses are listed below.

## Contents

- 100 rows: 54 from GSM8K, 46 from MATH (algebra, intermediate algebra, prealgebra, counting and probability, number theory, geometry, precalculus).
- Reasoning length: median 39 words (90th percentile 163, maximum 483). Median completion about 256 tokens including the final answer; the longest is 1,408.

## Compact by design

Traces were generated with the model's shortest reasoning setting (`reasoning_effort="low"`) and an instruction to be concise, and any output that hit the token cap was discarded. The result is brief, structured reasoning: set up, compute, check, box the answer. It is not long-form chain-of-thought.

## How it was made

- **Problems:** training splits of GSM8K and MATH only. They were also filtered (exact match and 10-gram overlap) against a private held-out evaluation set, which is not released.
- **Generation:** `gpt-oss-120b` served by GroqCloud, temperature 0.7, one sample per problem, `reasoning_effort="low"`, completion cap of 2,000 to 3,500 tokens depending on the run. Collected in November 2026.
- **Verification:** the last `\boxed{}` answer was compared with the reference answer after normalization of whitespace, units, currency, percent and degree signs, `\dfrac` versus `\frac`, and thousands separators. All 100 rows in this sample were re-checked, and every row that was not a character-for-character match differs only in formatting (units, symbols, spacing, or `\dfrac` versus `\frac`).
- **Filtering:** rows were dropped if truncated, if the reasoning was empty, repetitive, or contained CJK text, or if it discussed the chat setup instead of the math (for example mentions of "the user" or a policy). The 100 rows were scanned for URLs, email addresses, and API keys, and none were found.

## Limitations

- **Small sample:** 100 rows drawn at random from a larger set.
- **Terse reasoning:** see above. This is brief chain-of-thought, not long-form.
- **Skews easy:** one sample per problem plus a short-trace setting means harder problems are underrepresented.
- **Answer-checked, not step-checked:** a matching final answer does not guarantee every step is correct.
- **Automated matching has gaps:** some correct answers written in a different format (units in the reference answer, degree signs, matrices) were rejected during collection, so the pool slightly under-represents those answer styles.
- **Model-generated text:** the legal status of copyright in AI-generated text is unsettled, so no claim is made beyond the licenses of the inputs.
- Not affiliated with OpenAI, Groq, or the authors of GSM8K or MATH.

## Licenses and attribution

- **Problems:** GSM8K (OpenAI, MIT License) and MATH (Hendrycks et al., MIT License).
- **Reasoning and answers:** generated by `gpt-oss-120b`, released by OpenAI under the Apache 2.0 license and the gpt-oss usage policy, through GroqCloud.
- **This dataset** is released under the MIT License below.

```
MIT License

Copyright (c) 2021 OpenAI (GSM8K)
Copyright (c) 2021 Dan Hendrycks (MATH)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## References

- Cobbe et al., 2021. *Training Verifiers to Solve Math Word Problems* (GSM8K). arXiv:2110.14168.
- Hendrycks et al., 2021. *Measuring Mathematical Problem Solving With the MATH Dataset*. arXiv:2103.03874.
- OpenAI, 2025. *gpt-oss-120b & gpt-oss-20b Model Card*. arXiv:2508.10925.

## Citation

Scalar Prime, 2026. *Verified Math Reasoning Traces: 100-Row Sample.*
