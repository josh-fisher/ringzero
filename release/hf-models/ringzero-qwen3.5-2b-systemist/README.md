---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
base_model_relation: finetune
library_name: transformers
pipeline_tag: text-generation
tags:
  - ringzero
  - tool-calling
  - lora
  - qwen3.5
---

# ringzero Qwen3.5-2B systemist

The agent model of the 2B edition of [ringzero](https://github.com/tcsenpai/ringzero) 0.1.2, an experimental
x86-64 operating system whose language model runs in ring 0. "Systemist" is a LoRA fine-tune of
[Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) on ringzero's own tool calls: reading `/proc` and `/sys`,
files, settings, memory, programs, power, and asking the user when a request leaves out the target or the value.

| Path | What |
|---|---|
| `*.safetensors`, config and tokenizer files | the merged model, bf16, same layout as the base checkpoint (the vision tower is the base's, unchanged) |
| `lora/` | the LoRA adapter (PEFT), rank 8, alpha 16; base + adapter gives the merged weights exactly |

The ISO ships this model converted to the engine's Q8_0 format: `systemist-2b-q8_0-v3.asmbin` in
[Pleistocene/ringzero](https://huggingface.co/Pleistocene/ringzero) (`models/`). Exporting this repository's merged
weights with ringzero's `tools/export_weights.py` gives that file byte for byte (SHA-256 `2b382359...1a894a51`).

## Intended use

Inside ringzero, as the agent of the 2B edition. It was trained only with ringzero's system prompt,
tool list and tool-call grammar.

**Outside ringzero:** on BFCL (bf16, its own tools) it calls better when a call is right (parallel +13 pt) but refuses
much less (live irrelevance 69.8% -> 44.1%), and on When2Call it guesses arguments instead of asking (no call on
should-ask items 20% -> 7%); no ringzero tool names or paths leak. Prefer stock Qwen3.5-2B as a general tool caller
(docs/research/SYSTEMIST_TRANSFER.md in the ringzero repository).

## Training

- Recipe: LoRA rank 8, alpha 16, lr 5e-5, a one-epoch cosine schedule (1,653 steps) stopped at step 500; this is
  step 400, the best validation exact match whose quantized file passes the quality gate below.
- Target projections: the attention, DeltaNet and MLP projections of every block.
- Loss on the assistant's turn only (the tool call or the answer), after ringzero's system prompt and the request.

## Data

The training data is not published for now. It is TRAIN v2.2 of the ringzero repository: 9,912 records, each one
request to the agent with its target action (a tool call with its arguments, a question back to the user, or a plain
answer). Half are written from rules and templates, half are rewrites of those requests by a larger model
(Qwen3.5-9B) in its own words, checked by a blind judge that the rewrite still asks for the same thing. A read-only
check relabels or drops requests that only ask to read but were labelled with a write. 412 counter-examples cover
known mistakes (settings that do not exist, terse system questions, thanks after a read). Every target call passes
the tool validator, and no record overlaps the evaluation sets (6-gram, entity and exact checks). Languages: English
and Italian.

## Evaluation

The sealed test split of ringzero's tool-call evaluation: 722 requests in 27 classes, never used to train or tune
anything, run once inside the OS at temperature 0 with the grammar and confidence check on, the stock model and the
systemist on the same ISO. Wilson 95% intervals in brackets.

| 722 sealed items | stock Qwen3.5-2B q8 | **systemist q8** |
|---|---:|---:|
| turn outcome | 73.1% [69.8, 76.2] | **88.5% [86.0, 90.6]** |
| first call right | 73.0% [69.6, 76.1] | **89.3% [86.9, 91.4]** |
| fully right | 67.9% [64.4, 71.2] | **88.4% [85.8, 90.5]** |
| exact arguments | 93.4% (299/320) | **99.0% (382/386)** |
| unasked writes (of 464 items that change nothing) | 26 | **20** |
| crashes, wrong y/N handling | 0, 0 | 0, 0 |

Paired turn outcome: +15.4 points [+12.0, +18.7], 137 items won and 26 lost. On the 122 hand-written items alone:
66.4% to 87.7%.

**Drift (the M7 gate).** On a fixed text corpus (16 x 512 and 2 x 4096 tokens), the shipped Q8_0 file against the
base bf16: KLD 0.0263, top-1 agreement 92.49%, perplexity 10.076 to 10.316 (+2.4%); the gate is KLD <= 0.04 and
top-1 >= 92%. Quantization alone (stock q8 against bf16): KLD 0.0011, top-1 98.12%.

## Limits

- Chained requests ("read X and write it to Y"): 7 of 16 turns right, the same as stock, but the first call is right
  on 7 against stock's 12.
- One run per arm at temperature 0; the intervals are over items, not runs.
- Typos (16 of 25) and near-ties between tools (20 of 26) stay the weakest classes.
- The model can pick a wrong tool with high confidence; ringzero's confidence check and y/N confirmation are part of
  the measured system.

Full report: `docs/research/SEALED_TEST_012.md` and `docs/research/LORA_2B_V2.md` in the ringzero repository.

## License

Apache-2.0, as the base model.

## Citation

```bibtex
@software{ringzero_2026,
  title  = {ringzero: an x86-64 operating system with its language model in ring 0},
  author = {tcsenpai},
  year   = {2026},
  url    = {https://github.com/tcsenpai/ringzero},
  note   = {Qwen3.5-2B systemist, release 0.1.2}
}
```
