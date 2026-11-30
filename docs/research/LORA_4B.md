# T117: 4B tool-call LoRA "systemist" (the T111 recipe on Qwen3.5-4B q4)

RESULTS_PENDING

## Gates, written before any 4B result was looked at

**M7 gate on the shipped file.** The 4B ships as q4 (`--q4 mlp,mlp_down`: MLP Q4_0, the other projections and
embed/lm_head Q8_0, .asmbin v4). Quantization alone already moves the model away from its bf16 weights, so the gate
counts only the drift the LoRA adds on top of it:

- control: stock 4B q4 against the base bf16, KLD `K0` and top-1 `T0` (tools/q4_kld.py, plan `q4=mlp+mlp_down`,
  T111's corpus settings);
- T111's allowance over its own control (2B: stock q8 KLD 0.0011, top-1 98.12%; gate KLD <= 0.04, top-1 >= 92%):
  **+0.0389 KLD and -6.12 points of top-1**;
- a checkpoint passes when its merged q4 against the base bf16 has **KLD <= K0 + 0.0389 and top-1 >= T0 - 6.12**.

The bf16 drift of each merged checkpoint against the base bf16 (no quantization) screens checkpoints in step order with
the same two thresholds; the final choice is the best validation exact match among checkpoints whose **q4 file**
passes.

**Ship gate (in the OS, against stock 4B q4 on the same ISO).** Pass when all hold:

- dev fast (380) and dev hand (132): first call right improves, with the 95% CI of the paired difference above 0;
- unasked writes (items whose label changes nothing) not above stock, on fast and on hand;
- no class loses more than 1 item beyond noise (fail: a class whose items lost minus items won, paired against stock, is 2 or more);
- no kernel crash.

Numbers are measured unless marked **[E]**. Model jobs (rewrites, judges, training, merge, KLD, export, proxy) ran on one
GPU host of the fleet (16 GB, shared with live voice and chat services); the in-OS runs ran on the build box and the
second VM host (section 4 says which run ran where). No model ran on the Mac. The sealed test split was not run.

## 1. TRAIN v2.2 for the 4B

Same pipeline as T99/T111, with one change: the model-written half is written by the 4B itself (Qwen3.5-4B in ollama,
Q4_K_M, thinking off, temperature 0.8), not by the 9B. The 9B (Q4_K_M) stays the judge in both checks, as in T99/T111.
Targets, validator, filters, counter-examples and leak check are unchanged.

- **Rewrites** (`v21.py prompts`, share 0.6: the same 6,996 rule records T99 picked, 5 per prompt): 1,400 prompts, rc 0,
  979 s, 112,849 tokens, 115 tok/s. The 4B copies the original far more often than the 9B: **4,148 of 6,996 rewrites
  (59%) fail the copy filter** (word Jaccard >= 0.85; T99's 9B: 1,967 of 6,930 = 28%), 1,774 kept. A second round on
  the 4,992 records with no kept rewrite, with the "use your own words" rule (`v21.py prompts2 --redo-rejected`, new):
  999 prompts, rc 0, 733 s, 83,388 tokens. Kept after both rounds: **3,229** (T99: 3,907). Filter counts on 11,988
  rewrites: copy 6,849, lang 1,213, must 302, ask_answer 222, truncated 53, missing 47, lost_value 42, format 26, flip 5.
- **Label check** (T95's blind first-action judge, the 9B, temperature 0, 8 per prompt): J1 404 prompts, 232 s; J2 on
  the originals of the 1,124 disagreements, 141 prompts, 94 s. Agrees 1,952; disagrees on both, kept 598; **dropped
  509** (the rewrite changed the request); not checkable 153 (answers after a result); unparsed 14.
- **Build** (`v21.py build`, share 0.52): leaks reverted to the rule text 180 (6-gram 146, entity 22, exact 12), near
  duplicates 322, exact 3, validator failures 0, rule records trimmed 5,689: **8,830 records, 4,592 = 52.0%
  model-written** (T99's v2.1: 9,817 and 5,105).
- **Read-only judge** (`v22.py judge-in`, the 9B, 538 prompts, 210 s): rule records 1,723 judged, 26 READ (1.5%: the
  judge's false-flag rate); model-written 1,637 judged, 131 READ (8.0%; T111: 9.4%). Acted on against the original:
  5 kept (the original reads the same), 12 relabeled to a read, 60 back to the rule text, 54 dropped. settings_shell
  rewrites naming another `!set` key: 16 dropped.
- **Counter-examples**: T111's 412 (430 written, 18 dropped by the leak check), unchanged. Then 248 rule records trimmed.

| | T111 TRAIN v2.2 (2B, 9B-written) | **T117 TRAIN v2.2 (4B-written)** |
|---|---:|---:|
| records | 9,912 | **8,924** |
| model-written | 4,956 = 50.0% | **4,462 = 50.0%** |
| target calls, validator failures | 9,571, 0 | **8,475, 0** |
| hard leaks vs EVAL and tooleval300 | 0 and 0 | **0 and 0** |

Kinds: call 6,890, answer 1,316, next_call 322, conf_declined 244, final_answer 152. Languages: Italian 4,410, English
4,314, mixed 200. 29 classes, the smallest 199 records; model share per class 53% for most, lower where the 4B's
rewrites rarely survived the filters (mixed_lang 28%, near_tie 32%, settings_shell 32%, sysinfo 38%, multi_step 39%).

Data: `docs/spikes/lora4b/train_v22_4b.jsonl`; model outputs and stats in `docs/spikes/lora4b/gen/`.

## 2. Training

`tools/lora2b/train.py`, T111's recipe on the HF bf16 Qwen3.5-4B (4.22 B parameters): rank 8, alpha 16, lr 5e-5, the
same target projections (15.2 M trainable, 0.36%), one-epoch cosine schedule, stopped at step 600, validation and a
checkpoint every 50 steps (validation: 5% of TRAIN by id hash, 486 records; 8 records over 900 suffix tokens left out).

The 4B does not fit T111's trainer on 16 GB as is, so **gradient checkpointing** was added (`--grad-ckpt`): each decoder
layer is recomputed in backward. HF's own switch drops the cache under checkpointing, which the shared boot prefix
needs, so train.py wraps the layers itself and makes the suffix pass's cache writes non-mutating (prefix + suffix KV
returned, not stored), so a replay sees the same prefix state. Probe on 4 records: loss shared prefix 1.3398 vs plain
1.3442 (bf16 noise, as T99), gradient through the truncated prefix 64% off the full one (T99: 72%, the known cost of
not backpropagating through the prefix). Peak 11.0 GB at the default batch budget; 1.5 s per step.

Run: rc 0, 600 steps, 983 s, peak 11.0 GB.

| step | 0 | 100 | 200 | 300 | 400 | 500 | 550 | **600** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| val exact match | 47.7% | 67.5% | 76.5% | 79.0% | 80.7% | 81.7% | 81.5% | **83.3%** |
| val loss | 0.347 | 0.220 | 0.188 | 0.166 | 0.152 | 0.147 | 0.140 | 0.138 |

## 3. M7 gate on the shipped q4

Control and checkpoints on the M7 corpus settings (tools/q4_kld.py, 16 x 512 + 2 x 4096 tokens, 9,198 scored
positions), the base bf16 as reference.

| | KLD | top-1 | PPL ref -> model | gate |
|---|---:|---:|---|---|
| control: stock 4B q4 vs base bf16 (K0, T0) | 0.0376 | 92.56% | 8.548 -> 8.671 | |
| **gate: K0 + 0.0389, T0 - 6.12** | **<= 0.0765** | **>= 86.44%** | | |
| step 400, merged bf16 (screen) | 0.0359 | 92.89% | 8.548 -> 8.628 | pass |
| step 600, merged bf16 (screen) | 0.0448 | 92.12% | 8.548 -> 8.677 | pass |
| **step 600, merged q4 (the shipped file)** | **0.0682** | **90.06%** | 8.548 -> 8.766 (+2.5%) | **pass** |
| step 600, q4 vs its own bf16 (quantization only) | 0.0303 | 92.38% | 8.677 -> 8.766 | |

Step 600 has the best validation exact match of the run and its q4 file passes, with 0.0083 of KLD margin (top-1 has
3.6 points). As on the 2B, quantization adds to the LoRA's drift rather than hiding in it (0.0448 bf16 -> 0.0682 q4),
so the bf16 screen alone would overstate the margin. Longer training was not tried: the KLD margin left at step 600 is
about what 200 more steps added in bf16 (400 -> 600: +0.009) [E].

Exported as **`systemist-4b-q4_0mlp-v4.asmbin`** (the merged step 600, `export_weights.py --q4 mlp,mlp_down`),
3,361,755,072 bytes (the stock file's size), SHA-256
`c42e1422cd1bb6125de3b7912487257e0dfae94add8c98f3e3dee1c21a71bb47`. Not uploaded anywhere.

The 4B gate first ran out of VRAM on the GPU host when a live service loaded a model next to it: q4_kld.py now runs
lm_head in 512-row slices straight to the CPU (the same logits, 2 GB less VRAM for a 4k chunk).

**Offline proxy** (`hfeval.py`, HF bf16, first decision only, no grammar; the in-OS run below is the real number):

| proxy, first call right | stock 4B | systemist (step 600) |
|---|---:|---:|
| dev fast (380) | 335 = 88.2% [84.5, 91.0] | 370 = 97.4% [95.2, 98.6] |
| dev hand (132) | 97 = 73.5% [65.4, 80.3] | 119 = 90.2% [83.9, 94.2] |
