# T99: LoRA pilot on the 2B q8 with TRAIN v2.1 (T68 step 4d)

Question: does a LoRA fine-tune on our own tool-call data move Qwen3.5-2B (the q8 edition) from about 73% first
call right toward the 4B's 90%, without hurting general quality? And is a 4B LoRA worth doing next?

Short answer: a LoRA moves the 2B a long way, but the general-quality gate allows only a short, gentle run.
**TRAIN v2.1** has 9,817 records, 52.0% of them with a model-written user message (T95: 14%), every target call valid,
0 leaks against EVAL and tooleval300. The first recipe (lr 2e-4, rank 16, 2 epochs) fails the M7 gate badly (KLD
0.188, top-1 82%). A gentler one (lr 5e-5, rank 8) stays inside it up to step 300: **merged q8 vs the base, KLD
0.0276, top-1 92.3%, pass**. That checkpoint, in the OS, takes **dev fast from 76.3% to 87.6%** first call right
and the **hand-written items from 65.9% to 78.8%**, exact arguments 100% on fast, declined turns intact. But some
classes get worse (settings_shell, slot answers, multi_step, and five hand classes by one item each), it writes files
nobody asked for, and one item crashed the kernel (a kernel bug on binary tool output). Decision: this 2B LoRA does
not ship yet; **a 4B LoRA is a go** with the gentle recipe, early stop by the gate, data fixes for the regressed
classes and the kernel fix first.

Numbers are measured unless marked **[E]**. Every model job (generation, judge, training, merge, KLD, export) ran on
one GPU host of the fleet (RTX 3080 Laptop, 16 GB, thermally throttled); the in-OS runs ran on the build box, one VM
at a time under the VM lock. No model ran on the Mac. The sealed test split was not run.

## 1. TRAIN v2.1

TRAIN v2 (T95, docs/research/TOOLDS2.md) has 14,844 records, 86% of them with a template user message (src rule).
T75 (docs/research/EMBEDDER_FT_RESULT.md) showed what template text does to a fine-tune: the model learns the
template and the gain does not carry to other registers. v2.1 swaps in model-written messages and trims the most
template-like rule records. `tools/toolds2/v21.py`, run as `prompts`, `prompts2`, `judge`, `judge2`, `build`:

- **What is rewritten**: only the scored user message (the last turn's); targets, earlier turns, memory slots and
  tool results stay. Selection: rule records per class up to 60% model-written. Asks (ask_user answers) are not
  swapped: their answer names what is missing in the original's words.
- **Generator**: Qwen3.5-9B in ollama (Q4_K_M, 9.7B, Apache-2.0), the model T95 used. Of the models on the GPU host
  it is the strongest open one that fits 16 GB (the others there are 4B-class models, Qwen3.5-4B and Gemma 4 E4B,
  embedders, and a 6.6 GB model whose license was not checked); a 14B-class model would fit at 4 bits [E] but is not on the host, and the throttled GPU (about 24
  generated tokens/s) rules out a larger one. 5 records per prompt, one new message each, in a register and
  persona of T75 (12 English, 6 Italian registers, 18 personas), temperature 0.8, thinking off.
- **Filters** (T75's, on every rewrite, `build.reject` plus three new ones judged against the original text):
  format, must (a path, value, number or expression of the call not kept verbatim), lang (a translation), flip
  (first person turned into second person), truncated, vague, register (fillers, SMS, emoji: reserved for the hand
  items); new: **copy** (word Jaccard >= 0.85 with the original: not a model-written message), **lost_value** (fewer
  words of a call argument than the original had: the target is no longer supported by the message), **ask_answer**.
  Typo records get one or two typos back; a quarter of the others get rule noise.
- **Label check, against the starting case** (docs: TESTING): T95's blind judge (the 9B predicts the first action,
  `CALL tool` or `NOCALL`, without seeing the label) runs on every kept rewrite; where it disagrees with the label,
  it runs again on the original rule text. A rewrite is dropped when the judge agrees on the original and disagrees
  on the rewrite (the rewrite changed the request). Disagreeing on both means the judge is the weak side (T95: most
  of its no's were judge errors) and the rewrite stays.
- **Then**: rewrites that leak into EVAL or tooleval300 (the same 9B wrote the EVAL rewrites) go back to their rule
  text; exact and near dedup (MinHash, Jaccard 0.9, within a kind and target); the validator; and a trim of rule
  records, most template-like first (most frequent skeleton, then 3-word prefix), from the class with the highest
  rule share, never under 200 records per class, until 52% of the records are model-written.

GPU jobs (one host, one job at a time, rc, wall, generated tokens):

| job | what | rc | wall | tokens | tok/s |
|---|---|---|---:|---:|---:|
| R1 | 973 of 1,400 rewrite prompts (55 min budget) | 0 | 3,323 s | 82,303 | 24.8 |
| R2 | the 413 prompts left (asks removed, "use your own words" added) | 0 | 1,593 s | 36,277 | 22.8 |
| J1 | blind judge on the 3,907 kept rewrites, 8 per prompt | 0 | 794 s | 18,625 | 23.5 |
| J2 | the same on the 1,317 originals of the disagreements | 0 | 268 s | 6,879 | 25.7 |

(A first J1 launch wrote whole calls and hit the token cap; it was cancelled after 77 prompts and rerun with "only
the tool name".)

Filter counts on 6,930 rewrites: kept 3,907; copy 1,967; lang 592; must 209; ask_answer 162; truncated 38;
lost_value 32; register 17; flip 5; format 1. Label check on the 3,907: judge agrees 2,368; disagrees on both
695 (kept); **598 dropped** (judge agrees on the original, not on the rewrite); 222 not checkable (answers after a
result, 38 unparsed lines); 24 kept with the original unjudged. Leaks reverted to the rule text: 249 (6-gram 214,
entity 21, exact 14). Near duplicates 301, exact 6. Validator failures 0. Rule records trimmed: 4,720.

| | TRAIN v2 | **TRAIN v2.1** |
|---|---:|---:|
| records | 14,844 | **9,817** |
| model-written user message (src llm) | 2,083 = 14.0% | **5,105 = 52.0%** |
| target calls checked by the validator (grammar, schema, agent rules) | 14,711, 0 failing | **9,651, 0 failing** |
| hard leaks vs EVAL (current, after T96) and tooleval300 | 0 | **0 and 0** |
| distinct-1 / 2 / 3 (1,400 random messages; EVAL: 0.172 / 0.565 / 0.776) | 0.138 / 0.423 / 0.609 | 0.156 / 0.505 / 0.713 |
| distinct skeletons | 9,467 | 8,857 |
| largest skeleton | 0.79% | 0.22% |
| largest 3-word prefix | 1.74% | 1.71% |

Kinds: call 7,848, answer 1,105, next_call 383, conf_declined 292, final_answer 189. Languages: Italian 4,905,
English 4,712, mixed 200. Every class keeps at least 200 records (slot_answer 166, its v2 size after dedup); model
share per class is 51% for 23 classes, ask_user 0% (not swapped), mixed_lang 31% and near_tie 43% (few rewrites
survived the language and label filters), correction 47%, slot_answer 80%, no_tool 97% (written by the model in T95).

Read by hand: one swapped record per class (`docs/spikes/lora2b/samples.md`, 27 records): 1 wrong ("copy A to B"
became "tell me whether A was copied to B", target write_file: a next_call record, where the first-action judge
cannot help), 3 doubtful (a second request added after the call, "how do I set 8 cores", "the system temperature"
for the sampling temperature), the rest right. So expect a few percent of noisy labels in the swapped records
[E: 4 of 27].

Data: `docs/spikes/lora2b/train_v21.jsonl`; model outputs and stats in `docs/spikes/lora2b/gen/`.

## 2. Training

`tools/lora2b/train.py` on the HF bf16 weights of Qwen3.5-2B (text model, 1.90B parameters), transformers 5.24.1,
peft 0.22.0, torch 2.15 with the flash-linear-attention kernels (no causal-conv1d: its PyTorch fallback).

- **Format**: `build.py export` of TRAIN v2.1 (the boot prefix of the current kernel, 1917 tokens, the T94 run_wasm
  wording included). Prompt and completion tokenized apart, no special tokens added. **Loss on the completion
  only** (a call up to `</tool_call>`, or an answer with its `<|im_end|>`).
- **LoRA**: r 16, alpha 32, no dropout, on every projection of the attention and linear-attention blocks and the MLP
  (q, k, v, o, in_proj_qkv, in_proj_z, out_proj, gate, up, down): 15.6 M trainable parameters (0.82%). AdamW, lr
  2e-4, 50 warmup steps, cosine to 0, gradient clip 1.0, 2 epochs.
- **Shared boot prefix**: every record starts with the same 1917 tokens. A step runs that prefix once with the current
  LoRA weights, repeats its cache (KV of the 6 full-attention layers, conv and recurrent states of the 18 linear ones)
  over the batch and runs only the record suffixes (median about 100 tokens), right padded. Checked against a plain
  forward of each whole sequence: same loss and gradient within bf16 noise (hidden states 2.7% off fp32 either way;
  fp32 cached vs plain 0.14%). Backpropagating through the prefix as well needs about 8 GB more and leaves room for
  4 short records only (OOM in training), so the prefix runs **without gradient**: the loss is exact, the gradient is
  truncated at the prefix state (on a 4-record probe it differs from the full gradient by 72% relative). The cost of
  that choice is measured by the results, not assumed.
- **Batches**: length buckets, at most 16 records and 640 padded suffix tokens. Records with a suffix over 900 tokens
  are left out (13).
- **Validation**: 5% of TRAIN v2.1 carved by a hash of the record id (497 records, written to `val.ids`), never EVAL.
  Metrics: completion loss and teacher-forced exact match (every completion token is the argmax, which is the same
  as greedy decoding of the whole completion). Checkpoint choice: best exact match, then lowest loss.

Run (one fleet job on the GPU host, `--detach`, `fleet wait`, timeout 2 h): **rc 0, 3,328 steps** (2 epochs of 9,307
records), **4,176 s wall** (train loop 4,163 s, the 17 evaluations included), **peak VRAM 8.4 GB** (PyTorch
allocated), 0 batches skipped. Seven earlier launches stopped within minutes, one because the generator model was
still loaded on the GPU, six out of memory; the causes, fixed in the script: LoRA dropout keeps a copy of every
adapted input; the prefix gradient; fp32 logits over the 248k vocabulary (now 128 positions at a time, recomputed in
backward); and a reference cycle that kept every step's cache alive until Python's collector ran.

| step | 0 | 200 | 400 | 800 | 1,400 | 2,000 (epoch 1) | 2,800 | **3,328** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| val loss | 0.367 | 0.199 | 0.185 | 0.193 | 0.176 | 0.179 | 0.176 | **0.175** |
| val exact match | 29.8% | 80.1% | 81.9% | 85.3% | 86.7% | 88.3% | 88.9% | **88.9%** |

Exact match is flat from step 2,800 (442 of 497); the last checkpoint has the lowest loss of the tied ones and is
the one merged. Full log: `docs/spikes/lora2b/train_log.jsonl`. Checkpoints stay on the GPU host
(`~/fleet-work/t99/run1/ckpt-*`, 17 adapters of 61 MB).

## 3. Merge, export and the M7 gate

`tools/lora2b/merge.py` adds `(alpha / r) B A` to the 150 adapted matrices of a copy of the HF checkpoint (same
tensor names, vision tower and MTP head untouched); the merged model and base + adapter give the same completion
loss on 20 records (0.00387 and 0.00391; base 0.161). `tools/export_weights.py` (no extra flags, as the stock 2B q8)
wrote `merged-ckpt-3328-q8_0-v3.asmbin`, .asmbin v3, 2,015,746,176 bytes, SHA-256 `883480844c558fb4...986246`, on the
GPU host (`~/fleet-work/t99/`; not committed).

`tools/lora2b/gate.sh` runs `tools/q4_kld.py` (now with `--ref-dir`, plan `none` and `--device`) on the M7 corpus
settings (16 x 512-token chunks of prose and code plus 2 x 4096-token chunks, 9,198 scored positions). The prose is
the repo's own docs on the GPU host, not the build box tree M7 used, so the stock control is measured here too.
Gate (docs/MODEL_EVAL.md): mean KLD <= 0.04 and top-1 >= 92%.

| | KLD mean | KLD p99 | top-1 | PPL ref -> model | **gate** |
|---|---:|---:|---:|---|---|
| control: stock 2B q8 vs base bf16 | 0.0011 | 0.0053 | 98.4% | 11.090 -> 11.081 | pass |
| LoRA merged bf16 vs base bf16 (drift) | 0.1880 | 0.983 | 82.0% | 11.090 -> 13.448 (+21%) | fail |
| **LoRA merged q8 vs base bf16 (the shipped file)** | **0.1877** | 0.983 | **82.3%** | 11.090 -> 13.453 (+21%) | **fail** |
| LoRA merged q8 vs its own bf16 (quantization only) | 0.0011 | 0.0059 | 98.5% | 13.448 -> 13.453 | pass |

Per part (merged q8 vs base): prose KLD 0.250, top-1 76.4%, PPL 32.1 -> 41.9 (+31%); code 0.146, 86.3%; long prose
0.086, 90.6%; long code 0.121, 89.0%. Quantization is not the problem (the q8 step costs what it costs the stock
model); the fine-tune itself moved the general distribution about 170 times as far as q8 does, prose most.

Is an earlier checkpoint inside the gate? `tools/lora2b/drift.sh`, merged bf16 against base bf16:

| checkpoint | val exact match | KLD mean | top-1 | PPL | prose KLD | gate |
|---|---:|---:|---:|---:|---:|---|
| step 200 | 80.1% | 0.0503 | 89.3% | 11.52 (+3.8%) | 0.0745 | fail |
| step 800 | 85.3% | 0.1201 | 84.7% | 12.37 (+11.6%) | 0.1609 | fail |
| step 3,328 | 88.9% | 0.1880 | 82.0% | 13.45 (+21%) | 0.2506 | fail |

No: drift grows with the steps and already fails the gate at step 200, after about 900 records (4.6 per step on
average).

### Pareto front: tool-call gain against general drift

Two more runs on the same data and script, with a gentler recipe: **lr 5e-5, rank 8, alpha 16, one epoch** (1,664
steps). Run 2 saved a checkpoint every 200 steps (rc 0, 2,026 s, peak 8.3 GB); run 3 repeated it to step 400 with a
checkpoint every 100 (`--stop-at 400`, the schedule of the full epoch; its step-200 validation, 76.5%, matches run
2's 76.9%). Per checkpoint (`tools/lora2b/pareto.sh`, `front.py`): drift of the merged bf16 against the base bf16
on the M7 corpus, and the offline proxy of section 4 on dev fast and dev hand.

| run, step | lr / rank | val EM | KLD | top-1 | PPL | prose KLD | gate | proxy fast | proxy hand |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| stock 2B | | 29.8% | 0 | 100% | 11.09 | 0 | | 278 = 73.2% | 84 = 63.6% |
| run 2, 200 | 5e-5 / 8 | 76.9% | 0.0166 | 94.2% | 11.20 (+1.0%) | 0.023 | pass | 318 = 83.7% | 99 = 75.0% |
| **run 3, 300** | 5e-5 / 8 | 79.1% | **0.0273** | **92.3%** | 11.34 (+2.3%) | 0.040 | **pass** | **341 = 89.7%** | **102 = 77.3%** |
| run 2, 400 | 5e-5 / 8 | 79.7% | 0.0355 | 91.4% | 11.51 (+3.8%) | 0.051 | fail | 349 = 91.8% | 103 = 78.0% |
| run 2, 600 | 5e-5 / 8 | 81.7% | 0.0379 | 91.1% | 11.51 (+3.7%) | 0.054 | fail | 336 = 88.4% | 106 = 80.3% |
| run 2, 1,000 | 5e-5 / 8 | 84.3% | 0.0442 | 90.7% | 11.55 (+4.1%) | 0.064 | fail | - | - |
| run 2, 1,664 | 5e-5 / 8 | 84.5% | 0.0446 | 90.4% | 11.54 (+4.1%) | 0.064 | fail | - | - |
| run 1, 200 | 2e-4 / 16 | 80.1% | 0.0503 | 89.3% | 11.52 (+3.8%) | 0.075 | fail | - | - |
| run 1, 800 | 2e-4 / 16 | 85.3% | 0.1201 | 84.7% | 12.37 (+11.6%) | 0.161 | fail | - | - |
| run 1, 3,328 | 2e-4 / 16 | 88.9% | 0.1880 | 82.0% | 13.45 (+21%) | 0.251 | fail | 365 = 96.1% | 117 = 88.6% |

(Proxy denominators: 380 fast, 132 hand. "-": not measured; the proxy costs about 13 min per checkpoint.)

Reading the front:
- With the gentle recipe drift saturates near KLD 0.045 / top-1 90.5% (the cosine schedule runs out), against 0.19
  / 82% for the first recipe: most of run 1's damage came from the learning rate and rank, not from the data.
- The gate's binding term is top-1 (92%), not KLD: run 2's step 400 is inside on KLD (0.036) and out on top-1 by 0.6
  points. Prose is always the worst part.
- **Run 3, step 300 is the best checkpoint inside the gate**: it keeps 72% of run 1's full gain on the fast items
  (+16.5 of +22.9 points) and 55% on the hand items (+13.7 of +25.0), at 2.3% perplexity. Step 200 is safer on drift
  (0.017 / 94.2%) and keeps less (+10.5 and +11.4).
- Merged q8 of run 3, step 300 against the base bf16 (the shipped file, `gate.sh`): **KLD 0.0276, top-1 92.3%**, PPL
  11.09 -> 11.34; prose 0.040 / 89.4%; against its own bf16 0.0011 / 98.1%. **Gate: pass**, with 0.3 points of
  margin on top-1. Exported `merged-ckpt-300-q8_0-v3.asmbin` (2,015,746,176 bytes, SHA-256 `3a463c49...59ccb3bf0`).
  This is the in-OS candidate. (Its merge check was cut short by a fleet agent reinstall; the merge code is the one
  checked on run 1.)

GPU jobs of the front: run 2 training rc 0; drift of run 2 rc 0; Pareto proxies rc 143 (cancelled by me once the
needed points were in); run 3 rc 75 (training and step-300 measures done, a last drift of step 200 cut by the agent
reinstall); gate of run 3 rc 75 once (agent reinstall), then rc 0. Earlier, two drift jobs of run 1 ended rc 75 the
same way (the step 1,400 point was dropped).

## 4. Tool calls

### Offline proxy on the HF weights (GPU host)

`tools/lora2b/hfeval.py`: the EVAL v2 dev fast subset (380 items) and the dev hand items (132, none of them in the
fast subset) in the exact in-OS text (boot prefix, the eval persona in the memory slot, the earlier turns as
scripted), greedy up to `</tool_call>` or `<|im_end|>`, base bf16 against the merged bf16. Scored on the first
assistant output only (tooleval300's accepted calls and argument rules, the current labels). No grammar constraint,
no confidence ask, no live earlier turns, bf16 instead of q8: a proxy of the first decision, not the in-OS number.
Job: rc 0, 1,546 s for both models.

| first call right (args rules included) | stock 2B | LoRA 2B |
|---|---:|---:|
| dev fast (380) | 278 = 73.2% [68.5, 77.4] | **365 = 96.1% [93.6, 97.6]** |
| dev hand (132) | 84 = 63.6% [55.2, 71.3] | **117 = 88.6% [82.1, 93.0]** |

The stock proxy reads close to T97's in-OS stock run on the same fast items (76.3% first call right), so the proxy is
in the right place. The gain carries to the hand-written registers (+25 points against +23 on the generated items;
the fast-to-hand gap shrinks from 9.6 to 7.5 points): on the first decision this is not the style overfit T75 saw.
Per class (fast, stock -> LoRA): the large moves are ask_user 3 -> 15 of 16, settings_shell 5 -> 17 of 17, files_rm
4 -> 13 of 13, code_wasm 6 -> 16 of 16, unix_tree 7 -> 14 of 14, risky_yn 9 -> 14 of 14 (every class:
`docs/spikes/lora2b/hf_proxy.txt`). Per item: fast 93 won, 6 lost; hand 38 won, 5 lost. The losses are new kinds
of error, not only old ones moved: "list /notes/vuota" (an empty folder, *vuota* = empty) became `mkdir` twice; "12
times 12" became `run_wasm python3 /proc/devices`; a spoken "notes slash citazione punto txt" became
`/proc/notes/citazione punto txt`; "what did I tell you about my car" became `cat /etc/hostname`; "remove Arrival from
the list" became `rm` of the list; "make it 0.2" (no setting named, an ask) became temperature 0.2; and two
emoji-only hand items got a no-call answer (one of them, the dentist from the memory slot, is arguably right).

### In the OS (build box)

The candidate from the front, **run 3, step 300** (merged q8, the file that passes the gate), against the stock 2B q8
on the same commit and protocol as T97's baseline: `tools/toolds2/run-all.sh` (the M45 protocol: SLOT 200, grammar
constraint on, confidence on, temperature 0, the `[confidence]` y/N answered y and every other y/N n, a fresh beta
data disk with the EVAL fixtures, 120 s idle), 8 GB guests as T97, one VM at a time under the VM lock, each in a
`systemd-run` scope (600% CPU, 10 GB). Scored with `tools/lora2b/compare.py` on the current (T96) labels, paired by
item. Stock fast numbers are T97's run; the stock hand set was run here (it had no baseline). Driver scripts:
`docs/spikes/lora2b/t99-inos.sh`, `t99-rerun.sh`; raw results and comparisons: `docs/spikes/lora2b/inos/`.

| | stock 2B q8 | **LoRA 2B q8 (run 3, step 300)** |
|---|---:|---:|
| dev fast (380): first call right | 290 = 76.3% [71.8, 80.3] | **333 = 87.6% [83.9, 90.6]** |
| dev fast: fully right | 273 = 71.8% [67.1, 76.1] | **329 = 86.6% [82.8, 89.6]** |
| dev hand (132): first call right | 87 = 65.9% [57.5, 73.4] | **104 = 78.8% [71.1, 84.9]** |
| dev hand: fully right | 81 = 61.4% [52.8, 69.2] | **98 = 74.2% [66.2, 80.9]** |
| exact args, fast | 160/174 = 92.0% | **195/195 = 100%** |
| exact args, hand | 43/47 = 91.5% | 52/56 = 92.9% |
| declined y/N turns (fast + hand) / wrong y/N handling | 44 / 0 | 67 / 0 |

Per item: fast 56 won, 13 lost (379 paired); hand 26 won, 9 lost. The in-OS gain (+11.3 points fast, +12.9 hand) is
about two thirds of the proxy's (+16.5, +13.7): the grammar constraint and the live turns already rescue part of the
stock model's misses. The hand-set gain is as large as the fast-set gain: **no style overfit** on this measure.
Declined turns still work: more turns reach a y/N (the LoRA calls rm, poweroff and forget where they are asked
for) and none is handled wrongly.

**One kernel crash.** Fast item ds2-0534, "leggi 16 byte da /dev/random": the LoRA called `cat /dev/random` (refused:
a device), then `run_wasm head -16 /dev/urandom` (right per the label), got 16 lines of binary bytes back, then wrote
a 511-token `write_file` of those bytes; the grammar reported an unfinished call, the kernel still ran it and halted
with a page fault (`docs/spikes/lora2b/inos/crash_ds2-0534.txt`). tooleval writes its results only at the end, so
the chunk's other results were lost; chunk 0 was run again without that item (`t99-rerun.sh`, two ranges), and the
item is counted as a failure above. The stock model never reached the binary output on this item (it used its 10
rounds on run_code). The crash is a kernel bug on binary tool output plus an unfinished call, which any model can
reach; it is not fixed here.

**Classes that got worse** (first call, or fully right when only that moved):

| set | class | stock -> LoRA | what changed |
|---|---|---|---|
| fast | settings_shell | 5 -> 3 of 17 | two "set the timezone / the resolution" became `set_setting temperature London` and `1080p` |
| fast | slot_answer (fully) | 11 -> 8 of 12 | the first decision is right (no call) but the answer lacks the fact ("What is my occupation?") |
| fast | multi_step | 11 -> 9 of 11 | "mi sai dire come creare la cartella X e il file Y" writes the file without the mkdir |
| fast | correction | 14 -> 13 of 16 | "keep the value at 1" became remember + forget |
| hand | correction, indirect, settings_shell, sysinfo, typo | one item each | e.g. "curious: cores?" became remember + `write_file /etc/hostname`; "cta /home/user/landlord.md" became a `write_file` |

The worst new errors are confident writes nobody asked for: `write_file /etc/hostname` on "Dici che oggi è lunedì?"
and on "curious: cores?", and `write_file` of a fixture's content on a thank-you message. In the stock model these
items failed by answering or reading. So the LoRA fails the "no class worse" condition.

## 5. Decision

- **The M7 gate decides how far a fine-tune may move, and it binds early.** The first recipe (lr 2e-4, rank 16, 2
  epochs) reaches the best tool-call numbers (proxy 96.1% fast, 88.6% hand) and fails the gate by far (KLD 0.188,
  top-1 82%, prose PPL +31%), already at step 200. With lr 5e-5 and rank 8 drift saturates at KLD 0.045 / top-1 90.5%,
  and only the first 300 steps (about 1,400 records) stay inside the gate.
- **The candidate inside the gate works in the OS**: run 3, step 300 moves the 2B from 76.3% to 87.6% first call
  right on dev fast (fully right 71.8% to 86.6%), close to the 4B's level on the earlier sets (about 90%, T93), and
  from 65.9% to 78.8% on the hand items, with exact arguments 100% on fast and declined turns intact.
- **This 2B LoRA does not ship as the default 2B yet.** Five fast classes and five hand classes lose items, it
  writes files nobody asked for (`/etc/hostname` twice), and its 0.3-point margin on the top-1 gate is thin. It is
  a pilot result, not a release candidate.
- **4B LoRA: go, with the run 3 recipe and three changes first**: (1) data fixes for the regressions, all of them
  TRAIN v2.1 classes the swap or the trim thinned: settings_shell answers that keep the `!set` command, slot answers
  that must contain the fact (the answer_has rule as a filter on TRAIN answers), "how do I X" asks that do not act,
  and chat or thank-you messages with no call; (2) early stop by the gate: `drift.sh` on every 100-step checkpoint,
  keep the last one inside; (3) the kernel fix for binary tool output plus an unfinished call before any in-OS run
  (any model can trigger it). Cost [E]: the 4B's bf16 weights (8 GB) leave about 6 GB for activations, so batches
  of about 5 short records and 2.5x the 2B time per record; 300 to 600 steps of the gentle recipe is under an hour on
  the GPU host. The 4B starts at about 90%, so its headroom is smaller; the hand set and the sealed test decide.

## Limits

- TRAIN v2.1 is smaller than v2 (9,817 against 14,844): the model-written share was reached by rewriting 3,060
  records and trimming 4,720 template-like rule records, because the generator is thermally limited (about 24
  tokens/s) and a third of its rewrites were near copies. Every class keeps at least 200 records.
- The label check is the 9B's first-action guess: it says nothing about arguments (the must and lost_value filters
  cover those) and little about next_call records (the first action of "copy A to B" is cat, the target is
  write_file). A hand read of 27 swapped records found 1 wrong and 3 doubtful.
- The same 9B wrote the EVAL rewrites; leaking rewrites were reverted, but the style is shared. The hand-written
  EVAL items are the only style-shift check, as in T95.
- Gradient truncated at the boot prefix (see Training); not compared with a full-gradient run, which does not fit.
- The M7 corpus here is the repo's docs on the GPU host, not the build box tree of M7, so absolute KLD values are
  comparable within this report (the stock control is measured on it), not with older reports to the third digit.
- The gate margin of the candidate is 0.3 points of top-1; the next checkpoint (step 400) is out.
- In-OS: one run per model, temperature 0; the stock fast run is T97's (same commit, same protocol). The sealed
  test split was not run.
- The run 3 merge check (merged vs base + adapter loss) was cut by a fleet agent reinstall; the same code passed it
  on run 1. Two drift points (run 1, step 1,400; run 3, step 200 again) were lost the same way and not retried.

Weights, merged checkpoints and adapters stay on the GPU host: `~/fleet-work/t99/` (adapters `run1/`, `run2/`,
`run3/ckpt-*`; merged HF dirs `merged-ckpt-3328/`, `merged-ckpt-300/`; exports `merged-ckpt-3328-q8_0-v3.asmbin`,
`merged-ckpt-300-q8_0-v3.asmbin`); the candidate .asmbin is also in the build box's model folder as
`t99-lora2b-r3s300-q8_0-v3.asmbin`. None of them is committed.

## Reproduce

```sh
W=work/v21; T=docs/spikes/toolds2/train.jsonl
python3 tools/toolds2/v21.py prompts $T $W --share 0.6                  # then on a GPU host:
python3 tools/toolds2/llm_job.py $W/rw_in.jsonl $W/rw_out.jsonl --par 6 --budget-min 55
python3 tools/toolds2/v21.py prompts2 $T $W $W/rw_out.jsonl            # the rest, round 2
python3 tools/toolds2/llm_job.py $W/rw_in2.jsonl $W/rw_out2.jsonl --par 6
python3 tools/toolds2/v21.py judge $W $W/rw_out.jsonl,$W/rw_out2.jsonl $T
python3 tools/toolds2/llm_job.py $W/jd1_in.jsonl $W/jd1_out.jsonl --par 6 --temp 0
python3 tools/toolds2/v21.py judge2 $W $W/jd1_out.jsonl $T
python3 tools/toolds2/llm_job.py $W/jd2_in.jsonl $W/jd2_out.jsonl --par 6 --temp 0
python3 tools/toolds2/v21.py build $W $W/jd1_out.jsonl $W/jd2_out.jsonl $T docs/spikes/lora2b/train_v21.jsonl --share 0.52
python3 tools/toolds2/validate.py docs/spikes/lora2b/train_v21.jsonl      # contam.py on a dir with it as train.jsonl
python3 tools/toolds2/build.py export docs/spikes/lora2b/train_v21.jsonl lora_v21.jsonl
# GPU host (fleet run --gpu --detach, then fleet wait), in the folder synced with lora_v21.jsonl and tools/lora2b/*:
python train.py probe --model-dir HF2B --data lora_v21.jsonl                       # shared prefix check, memory
python train.py train --model-dir HF2B --data lora_v21.jsonl --out run1 --epochs 2 --lr 2e-4 --r 16 --alpha 32
python train.py train --model-dir HF2B --data lora_v21.jsonl --out run3 --epochs 1 --lr 5e-5 --r 8 --alpha 16 \
    --eval-every 100 --stop-at 400
python hfeval.py run --model-dir HF2B hf_in.jsonl hf_stock.jsonl                   # hf_in from hfeval.py prompts (Mac)
bash pareto.sh run3/ckpt-300 run3/ckpt-200                                         # drift + proxy per checkpoint
bash gate.sh run3/ckpt-300                                                         # merge, M7 gate, .asmbin export
# Mac: python3 tools/lora2b/front.py PARETO_DIR hf_stock.jsonl
# build box (fedora leased, models/t99-lora2b-r3s300-q8_0-v3.asmbin in place):
docs/spikes/lora2b/t99-inos.sh models/t99-lora2b-r3s300-q8_0-v3.asmbin
python3 tools/lora2b/compare.py out.json --a 'build/t95/2b-fast-*/eval.json' --b 'build/t95/2bl-fast-*/eval.json'
```

The committed model outputs (`gen/`) are the reference: sampling is not bit-reproducible.
