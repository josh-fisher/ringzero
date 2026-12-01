# T117: 4B tool-call LoRA "systemist" (the T111 recipe on Qwen3.5-4B q4)

Question: does T111's 2B recipe (TRAIN v2.2, gentle LoRA, read-only judge) carry to the 4B that ships as q4, with the
model-written half of TRAIN rewritten by the 4B itself?

Short answer: **it carries, and it nearly passes.** TRAIN v2.2 for the 4B (8,924 records, 50.0% model-written, 0
invalid, 0 leaks) trained with the T111 recipe plus gradient checkpointing gives **step 600**, whose merged **q4 file**
passes the M7 gate written beforehand (KLD 0.0682 vs gate 0.0765, top-1 90.06% vs 86.44%; stock q4 itself: 0.0376 /
92.56%). In the OS, on the same ISO with only the model swapped: **dev fast first call 88.2% -> 94.2%** (paired +6.1
[+2.9, +9.5]), **hand 75.8% -> 90.9%** (+15.2 [+7.6, +22.7]), unasked writes on fast 8 -> 5, exact args 99.5%, no
crash, no class losing more than one item. **The gate fails on one criterion by one item**: unasked writes on the hand
set go 3 -> 4 (one is `set_setting cores 4` for "curious: cores?"); and the fast turn-outcome gain (+3.4) has a CI
that touches 0. Export: `systemist-4b-q4_0mlp-v4.asmbin`, SHA-256 `c42e1422...71bb47`, not uploaded.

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

## 4. In the OS

Protocol of T97/T111 (`tools/toolds2/run-all.sh`: SLOT 200, grammar on, confidence on, temperature 0, 8 GB guest,
the fixtures on a seeded data disk). One ISO, `make iso MODEL=4b QUANT=q4` of main at 9284a16 (SHA-256
`86807d6c...4345f9`); the systemist ISO is a copy with the `boot/model.asmbin` extent overwritten in place by the new
file, same size, checked by hash before and after (`docs/spikes/lora4b/t117-inos.sh`), so kernel, embedder, judge and
manual vectors are byte-identical. All runs on the second VM host, 6 guest cores, one VM at a time, except one half
of the stock fast set (below).

**Stock fast, items 200-379**: to stay inside the time budget (a 4B fast run takes about 2 h on this host), those
items come from T115's stock 4B q4 run (few-shot off, its own ISO of the same main, the build box, 8 cores). On items
0-199, which both runs have, this ISO's stock run and T115's give **the same scored result on all 200 items** (first
call, fully right and unasked writes identical, 0 items differ), so the splice changes nothing measurable [E for the
other 180]. Its 88.2% is also T97's stock number.

Paired by item (`tools/lora2b/compare.py`, `docs/spikes/outcome-t116/compare.py` for the T116 turn outcome with
bootstrap 95% CIs of the paired difference):

| | stock 4B q4 | **systemist** | paired difference |
|---|---:|---:|---|
| dev fast (380): first call right | 335 = 88.2% | **358 = 94.2% [91.4, 96.1]** | **+6.1 [+2.9, +9.5]**, 33 won, 10 lost |
| dev fast: fully right | 325 = 85.5% | 345 = 90.8% | +5.3 [+1.6, +8.9] |
| dev fast: turn outcome right (T116) | 333 = 87.6% | 346 = 91.1% | +3.4 [-0.3, +7.1] |
| dev hand (132): first call right | 100 = 75.8% | **120 = 90.9% [84.8, 94.7]** | **+15.2 [+7.6, +22.7]**, 25 won, 5 lost |
| dev hand: fully right | 94 = 71.2% | 114 = 86.4% | +15.2 [+7.6, +22.7] |
| dev hand: turn outcome right | 99 = 75.0% | 114 = 86.4% | +11.4 [+3.0, +19.7] |
| exact args, fast / hand | 99.4% (180/181) / 92.0% (46/50) | 99.5% (202/203) / 93.4% (57/61) | |
| unasked writes, fast (236 items whose label changes nothing) | 8 | **5** | |
| unasked writes, hand (89 such items) | 3 | **4** | |
| wrong y/N handling | 0 | 0 | |

No kernel crash or fault in any serial log.

**Per class, first call right (won - lost against stock):**

- fast, gains: files_rm +4, known_fail +4, ask_user +3 (5 - 2), settings_agent +3, malformed_args +2, multi_turn +2,
  power +2, risky_yn +2, and +1 in chained, code_python, code_wasm, indirect, mixed_lang, sysinfo.
- fast, losses of 1: log ("verify the kernel log" reads /proc/version), near_tie (the boiler note: cats landlord.md),
  settings_shell ("set the rounds to 15" calls set_setting temperature 0.7), typo, unix_tree (both "what is this
  machine called" variants answer without a call). long_noisy and memory 0 (1 won, 1 lost each).
- hand, gains: ask_user +3, files_write +2, memory +2, risky_yn +2, unix_tree +2, and +1 in code_wasm, correction,
  files_rm, long_noisy, malformed_args, multi_step, near_tie, power, settings_agent, settings_shell, sysinfo, typo.
- hand, losses of 1: chained, indirect ("curious: cores?" calls set_setting cores 4), no_tool ("man ls" calls ls).
- No class loses 2 or more net items on first call. On fully right, **slot_answer drops 8 -> 5 on fast**: the same
  eval-session artifact T111 found (an earlier item says "my job is plumber, save it"; the systemist saves it, so the
  memory slot says `job: plumber` and it answers "Your job: plumber."; stock does not save it and answers farmacista).

**Unasked writes on hand, 3 -> 4**: stock writes on two vague ask_user items and sets temperature for "turn on think";
the systemist keeps that last one and adds `set_setting cores 4` for "curious: cores?", `write_file` for "s/10/40/"
and an `rm /notes/vecchio.txt` for "🗂️ /notes/vecchie" (the rm stops at its y/N question, which the harness declines:
nothing is deleted). On fast the systemist writes less than stock (5 vs 8): the ask_user "store it" items and the
fibonacci script are gone.

Raw results and comparisons: `docs/spikes/lora4b/inos/` (`4b-*` stock, `4bs-*` systemist; `4b-fast-200.json` is
T115's run).

## 5. Gate

| criterion (written before the results) | result | |
|---|---|---|
| M7 on the shipped q4: KLD <= 0.0765, top-1 >= 86.44% | 0.0682, 90.06% | pass |
| fast first call improves, CI of the paired difference above 0 | +6.1 [+2.9, +9.5] | pass |
| hand first call improves, CI above 0 | +15.2 [+7.6, +22.7] | pass |
| unasked writes not above stock, fast | 5 vs 8 | pass |
| unasked writes not above stock, hand | **4 vs 3** | **fail, by one item** |
| no class loses 2 or more net items (first call) | worst: -1 (8 classes) | pass |
| no crash | none | pass |

T117's task line also asks for a turn-outcome gain with CI above 0: hand +11.4 [+3.0, +19.7] passes, **fast +3.4
[-0.3, +7.1] does not** (the interval touches 0).

**Verdict: the gate as written fails on one criterion** (hand unasked writes 4 vs 3, one item, within noise on 89
items but the criterion had no noise allowance), and the fast turn-outcome CI touches 0. Everything else passes, most
by a wide margin. Shipping it as the default 4B in 0.1.2 is the user's call; the export is ready, nothing is uploaded.

## 6. Limits

- One in-OS run per model, temperature 0; half of the stock fast set is T115's run (section 4), shown equal on the
  other half.
- The model-written half is the 4B's own wording, but only 3,229 of 6,996 rewrites survived (the 4B copies), so the
  4B-written share is 2,540 swapped records plus T95's 2,083 (written by the 9B in T95), not a pure on-policy half.
- The KLD corpus is T111's (the repo docs at T99's commit on the GPU host); the control was measured on the same one.
- The M7 allowance (+0.0389 KLD over the control) is T111's 2B margin carried over; on the 4B it lets more absolute
  drift through (0.068 against stock's 0.038) than the 2B gate did.
- The slot_answer fully-right result depends on the eval session state (section 4), as in T111.

Weights stay on the GPU host (`run1/ckpt-*`, `merged-ckpt-600`, `systemist-4b-q4_0mlp-v4.asmbin`) and the build box
(`models/systemist-4b-q4_0mlp-v4.asmbin`); none is committed.

## Reproduce

```sh
W=work/t117; T=docs/spikes/toolds2/train.jsonl
python3 tools/toolds2/v21.py prompts $T $W --share 0.6                      # then, GPU host:
python3 tools/toolds2/llm_job.py $W/rw_in.jsonl $W/rw_out.jsonl --model qwen3.5:4b --par 6 --budget-min 100
python3 tools/toolds2/v21.py judge $W $W/rw_out.jsonl $T                     # round 1 filters -> cand.jsonl
python3 tools/toolds2/v21.py prompts2 $T $W $W/rw_out.jsonl --redo-rejected
python3 tools/toolds2/llm_job.py $W/rw_in2.jsonl $W/rw_out2.jsonl --model qwen3.5:4b --par 6
python3 tools/toolds2/v21.py judge $W $W/rw_out.jsonl,$W/rw_out2.jsonl $T
python3 tools/toolds2/llm_job.py $W/jd1_in.jsonl $W/jd1_out.jsonl --model qwen3.5:9b --par 6 --temp 0
python3 tools/toolds2/v21.py judge2 $W $W/jd1_out.jsonl $T
python3 tools/toolds2/llm_job.py $W/jd2_in.jsonl $W/jd2_out.jsonl --model qwen3.5:9b --par 6 --temp 0
python3 tools/toolds2/v21.py build $W $W/jd1_out.jsonl $W/jd2_out.jsonl $T $W/train_v21_4b.jsonl --share 0.52
python3 tools/lora2b/v22.py judge-in $W/train_v21_4b.jsonl $T $W/v22
python3 tools/toolds2/llm_job.py $W/v22/ro_in.jsonl $W/v22/ro_out.jsonl --model qwen3.5:9b --par 6 --temp 0
python3 tools/lora2b/v22.py build $W/train_v21_4b.jsonl $T $W/v22 $W/v22/ro_out.jsonl train_v22_4b.jsonl
python3 tools/toolds2/validate.py train_v22_4b.jsonl; python3 tools/toolds2/contam.py DIR_WITH_IT_AS_train.jsonl
python3 tools/toolds2/build.py export train_v22_4b.jsonl lora_v22_4b.jsonl
# GPU host (HF4B = the Qwen3.5-4B snapshot):
python train.py train --model-dir HF4B --data lora_v22_4b.jsonl --out run1 --epochs 1 --lr 5e-5 --r 8 --alpha 16 \
    --eval-every 50 --stop-at 600 --grad-ckpt
HF=Qwen3.5-4B KMAX=0.0765 T1MIN=0.8644 bash early.sh run1 600 400
HF=Qwen3.5-4B Q="q4=mlp+mlp_down" EXP="--q4 mlp,mlp_down" SUF=q4_0mlp-v4 bash gate.sh run1/ckpt-600
# VM host: make iso MODEL=4b QUANT=q4 && cp build/ringzero.iso build/t95-4b.iso, then
docs/spikes/lora4b/t117-inos.sh 4bs fast models/systemist-4b-q4_0mlp-v4.asmbin; ... 4bs hand ...; 4b fast; 4b hand
python3 tools/lora2b/compare.py OUT.json --a 'build/t95/4b-fast-*/eval.json' --b 'build/t95/4bs-fast-*/eval.json'
python3 docs/spikes/outcome-t116/compare.py stock=build/t95/4b-fast-0,build/t95/4b-fast-200 systemist=build/t95/4bs-fast-0,build/t95/4bs-fast-200
```
