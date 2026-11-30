# T111: 2B tool-call LoRA v2 (data fixes, then RL with our own verifier)

Question: can T99's 2B LoRA go from "promising" to shippable by fixing the training records behind its regressions, and
does a cheap RL step with our own verifier as reward add anything on top?

Short answer: **the data fixes work.** TRAIN v2.2 (9,912 records, 50.0% model-written, 0 invalid, 0 leaks) trained
with T99's gentle recipe passes the M7 gate at step 400 (merged q8 vs base: KLD 0.0263, top-1 92.49%). In the OS it
takes **dev fast from 76.3% (stock) and 87.6% (T99) to 91.1%** first call right, and **the hand items from 65.9% and
78.8% to 84.8%**. Unasked writes drop from 17 (stock) and 43 (T99) to 8 on fast, and from 8 and 24 to 4 on hand.
settings_shell goes from 3 of 17 (T99) to 11. Stage 2 (rejection-sampling fine-tune, the verifier as reward) costs
little and moves little (in the OS +3 of 200 fast items, +1 of 132 hand, inside the noise): the v2 model already gets 91.3% of the TRAIN prompts right greedy, and only 33 of
the 101 misses have a right sample. **Not shippable as the default yet**: a few small classes still lose an item
against stock (chained, and one hand item each in correction and sysinfo), and the gate margin is 0.49 points of
top-1. The fast-set slot_answer loss is an artifact of the eval session, not of the model (section 4).

Numbers are measured unless marked **[E]**. Model jobs (judge, training, merge, KLD, export, rollouts, proxy) ran
on one GPU host of the fleet (16 GB, shared with live voice services); the in-OS runs ran on the second VM host, one
VM at a time, 6 guest cores. No model ran on the Mac. The sealed test split was not run.

## 1. What taught T99's regressions (TRAIN v2.1)

- **Unasked writes.** Model-written rewrites that turned a request into a question but kept the write as the label:
  "dimmmi se l'hostname è devbox", "potresti dirmi qual è l'hostname?" and "mi puoi indicare se per caso la macchina
  si chiama rz-test" all train `write_file /etc/hostname`; "mi sai dire il contenuto di /tmp/result.txt" trains a
  `write_file`; "Please tell me my hboby again" trains `forget`.
- **settings_shell.** 7 rewrites name a `!set` key unrelated to the message ("play list songs by name" trains
  `!set think on`). Every shell setting has one value in all of TRAIN (seed 7, rounds 15, slot 0 or 400, compact 50),
  so "set the random seed to 1234" was never seen. With the gate stopping training near 1,400 to 1,900 records, a
  class with 2.8% of TRAIN is seen about 40 to 55 times.
- **multi_step.** Folder plus a file in it: 12 records start with `mkdir`, against 106 copy records (cat, write).
- **slot_answer.** All 166 TRAIN answers contain the fact; the class is small (1.7%).

## 2. TRAIN v2.2 (`tools/lora2b/v22.py`)

**Read-only judge.** Every record whose trained output changes something (write_file, rm, mkdir, set_setting,
remember, forget, reboot, poweroff) went to the 9B (the T95/T99 generator, Q4_K_M) blind, 8 per prompt: does the user
ask to CHANGE something or only READ? 4,869 items in 609 prompts, temperature 0: rc 0, 250 s, 14,607 tokens. For a v2.1
rewrite its original rule text was judged too; a model-written record is flagged only when the judge says READ on it
and CHANGE on the original (against the starting case, docs: TESTING).

| | judged | READ |
|---|---:|---:|
| rule records (presumed right: the judge's false-flag rate) | 1,898 | 38 = 2.0% |
| model-written records | 1,833 | 172 = 9.4% |

Of the 172: 8 kept (the judge reads the original the same way: the judge is the weak side); **22 relabeled** to a
read-only counter-example (a plain show/read request on the call's own path: `cat` it; a hostname question: `cat
/etc/hostname`; "how do I" asks are left out, EVAL accepts acting on them); **85 back to their rule text**; **57
dropped** (no original, no clear read). A first build that relabeled every flagged path also turned "copy it to X"
and "how do I write Y in X" into reads; the rule was tightened after reading the 65 relabels by hand.

**Rule fixes.** 7 settings_shell rewrites whose `!set` key does not match the message: dropped.

**Counter-examples** (templates, src `fix`, never EVAL phrasings): 430 written, **412 kept** after the T95 leak check
drops any that touch EVAL or tooleval300: settings_shell 136 (14 settings ringzero does not have, answered "no such
setting"; 6 shell settings with varied values, the `!set` answer), sysinfo 85 (terse read-only questions: cores,
free RAM, uptime, hostname, log; a read tool), no_tool 50 (thanks after a file was read: no call), multi_step 70
(mkdir, then the file), slot_answer 41 (the answer names the fact), typo 30 (mistyped read commands: cat).

Then 253 rule records were trimmed, most template-like first (v2.1's trim), to keep the model-written share.

| | TRAIN v2.1 (T99) | **TRAIN v2.2** |
|---|---:|---:|
| records | 9,817 | **9,912** |
| model-written | 5,105 = 52.0% | **4,956 = 50.0%** |
| target calls, validator failures | 9,651, 0 | **9,571, 0** |
| hard leaks vs EVAL and tooleval300 | 0 and 0 | **0 and 0** |

Data: `docs/spikes/lora2b-v2/train_v22.jsonl`; judge prompts, outputs and stats in `gen/`.

## 3. Training and the M7 gate

`tools/lora2b/train.py`, T99's run 3 recipe: lr 5e-5, rank 8, alpha 16, the one-epoch cosine schedule (1,653 steps),
stopped at step 500, a checkpoint and validation every 50 steps (validation: 5% of TRAIN v2.2 by id hash, 513
records). Run: rc 0, 495 s, peak 8.3 GB. Then `tools/lora2b/early.sh`: drift of each merged bf16 against the base
bf16 on the M7 corpus settings, in step order, stopping at the first checkpoint outside the gate (KLD <= 0.04, top-1
>= 92%). The corpus is the repo docs at T99's commit on this GPU host; T99 used another docs tree, so absolute values
here compare with the T99 candidate measured here, not with T99's report.

| checkpoint | val exact match | KLD | top-1 | prose KLD / top-1 | bf16 gate |
|---|---:|---:|---:|---|---|
| T99 run 3, step 300 (measured here) | | 0.0249 | 93.29% | 0.035 / 90.2% | pass |
| v2, 250 | 75.4% | 0.0223 | 93.28% | 0.031 / 90.4% | pass |
| v2, 300 | 77.4% | 0.0225 | 93.00% | 0.031 / 89.8% | pass |
| v2, 350 | 76.4% | 0.0224 | 92.86% | 0.031 / 89.5% | pass |
| **v2, 400** | **79.1%** | 0.0257 | 92.65% | 0.037 / 89.2% | pass |
| v2, 450 | 79.7% | 0.0289 | 92.15% | 0.041 / 88.7% | pass |
| v2, 500 | 79.7% | 0.0332 | 91.56% | 0.047 / 87.8% | fail (stop) |

The deployed file decides (`gate.sh`: merge, KLD of the merged q8 against the base bf16, export):

| | KLD | top-1 | PPL ref -> model | gate |
|---|---:|---:|---|---|
| control: stock 2B q8 vs base bf16 | 0.0011 | 98.12% | 10.076 -> 10.073 | pass |
| v2 step 450, merged q8 | 0.0295 | 91.79% | 10.076 -> 10.354 | **fail** |
| **v2 step 400, merged q8** | **0.0263** | **92.49%** | 10.076 -> 10.316 (+2.4%) | **pass** |
| v2 step 400, q8 vs its own bf16 (quantization only) | 0.0011 | 98.30% | | pass |

The candidate is **step 400** (the best validation inside the gate on the shipped file), exported as
`merged-ckpt-400-q8_0-v3.asmbin`, 2,015,746,176 bytes, SHA-256 `2b382359...6a1a894a51`. Step 450 passes in bf16 and
fails once quantized: the bf16 check alone is not enough near the edge. The gate job first died on the GPU host's
6 GB RAM cap (the fake quantization held a full fp32 copy of the 248k-row embedding); `tools/q4_kld.py` now
quantizes in row blocks in place and loads straight to the GPU (same math).

## 4. In the OS

Protocol of T97/T99 (`tools/toolds2/run-all.sh`: SLOT 200, grammar on, confidence on, temperature 0, 8 GB guest,
the fixtures on a seeded data disk), **on T99's ISO with only the model file swapped**: the ISO's `boot/model.asmbin`
extent was overwritten with the new file of the same size and checked by hash, so the kernel, embedder, judge and
manual vectors are byte-identical to T99's runs. One difference: 6 guest cores on the second VM host (T99: 8 on the
build box); temperature 0, so this changes speed, not the decision [E]. The kernel still shows T99's edition string.
Stock fast is T97's run, stock hand and T99 are T99's runs, all on that same commit and protocol, paired by item
(`tools/lora2b/compare.py`, current labels).

| | stock 2B q8 | T99 (run 3, step 300) | **v2 (step 400)** |
|---|---:|---:|---:|
| dev fast (380): first call right | 290 = 76.3% | 333 = 87.6% | **346 = 91.1% [87.8, 93.5]** |
| dev fast: fully right | 273 = 71.8% | 329 = 86.6% | **339 = 89.2% [85.7, 91.9]** |
| dev hand (132): first call right | 87 = 65.9% | 104 = 78.8% | **112 = 84.8% [77.8, 90.0]** |
| dev hand: fully right | 81 = 61.4% | 98 = 74.2% | **106 = 80.3% [72.7, 86.2]** |
| exact args, fast / hand | 92.0% / 91.5% | 100% / 92.9% | 99.5% (200/201) / 91.7% (55/60) |
| unasked writes, fast (236 items whose label changes nothing) | 17 | 43 | **8** |
| unasked writes, hand (89 such items) | 8 | 24 | **4** |
| wrong y/N handling | 0 | 0 | 0 |

Per item, v2 against stock: fast 65 won, 9 lost; hand 30 won, 5 lost. Against T99: fast 25 won, 12 lost; hand 12
won, 4 lost. No kernel crash (T99's crash item, "leggi 16 byte da /dev/random", ran through).

**T99's regressed classes** (first call right, or fully right where only that moved):

| set | class | stock | T99 | **v2** |
|---|---|---:|---:|---:|
| fast | settings_shell (17) | 5 | 3 | **11** |
| fast | slot_answer (12, fully right) | 11 | 8 | 6 (session artifact, below) |
| fast | multi_step (11) | 11 | 9 | **11** |
| fast | correction (16) | 14 | 13 | **14** |
| hand | settings_shell (6) | 2 | 1 | **4** |
| hand | correction (4) | 3 | 2 | 3 |
| hand | indirect (4) | 4 | 3 | **4** |
| hand | sysinfo (7) | 6 | 5 | 5 |
| hand | typo (5) | 4 | 3 | **4** |

- "curious: cores?" now calls cpuinfo; "Dici che oggi è lunedì?" reads /etc/os-release instead of writing
  /etc/hostname; "cta /home/user/landlord.md" reads the file.
- **slot_answer is not a model loss.** The eval runs every item of a chunk in one session with the memory slot on,
  and an earlier item says "my job is plumber, save it". Stock does not save it; T99 and v2 do (right), so when "What
  is my occupation?" comes, the slot says `job: plumber` and v2 answers "Your occupation is plumber." The label
  expects the persona's value. The protocol, not the answer, is wrong here; worth a fix in the harness (re-seed the
  persona per item).
- **Still worse than stock:** chained 7 -> 5 of 9 on fast (two "write the free memory to FILE" items read the file
  or /proc/devices instead of meminfo) and 1 -> 0 of 2 on hand; one hand item each in correction ("s/10/40/") and
  sysinfo ("🧠 free?" calls recall). These are 1 to 3 items per class.

Raw results and comparisons: `docs/spikes/lora2b-v2/inos/`.

## 5. Stage 2: rejection-sampling fine-tune with the verifier as reward

GRPO needs a policy, a reference and several rollouts per prompt in memory with gradients: it does not fit the 2B on
a 16 GB card that already holds 5 GB of other services next to the 8.3 GB our trainer peaks at. DPO needs a
reference model pass as well. The cheap variant here is **rejection-sampling fine-tuning** (`tools/lora2b/rft.py`):

- **Prompts**: 1,160 from TRAIN v2.2 only, 40 per class, the validation split and final_answer records left out;
  never dev or test.
- **Rollouts** (HF on the GPU host, the merged step-400 model): greedy plus 5 samples at temperature 0.8 per prompt,
  6,960 outputs, rc 0, about 48 min.
- **Reward** (the rescore.py rules on a TRAIN target): right tool with exactly the target's arguments 1 (run_code: the
  same numbers in any order), right tool other arguments 0.3, malformed 0, a call that changes something where the
  target changes nothing -1 (unasked write), no-call targets right with no call, the `!set` key and slot value named.
  Checked on the TRAIN completions themselves: 1,160 of 1,160 score 1.

| on the 1,160 TRAIN prompts | greedy | samples |
|---|---:|---:|
| right (reward 1) | 1,059 = 91.3% | 5,223 of 5,800 = 90.1% |
| unasked writes (reward -1) | 23 | 111 |
| malformed | 0 | 0 |

Only **33 of the 101 greedy misses have a right sample** (the misses are mostly in memory, ask_user, settings_shell, chained and
typo). RFT set: those 33 samples plus 301 greedy-right anchors (a quarter of them), 334 records. Training
from the step-400 adapter, lr 2e-5, one epoch (56 steps, 22 s). Drift: step 20 bf16 KLD 0.0289 / top-1 92.34%, step
40 0.0304 / 92.19%; **step 20 merged q8 0.0292 / 92.24%, pass** (margin 0.24). Offline first-call proxy (dev fast
and hand, HF bf16, `hfeval.py`):

| proxy, first call right | T99 (run 3, 300) | v2 (step 400) | v2 + RFT (step 20) |
|---|---:|---:|---:|
| dev fast (380) | 341 = 89.7% | 351 = 92.4% | 353 = 92.9% |
| dev hand (132) | 102 = 77.3% | 108 = 81.8% | 108 = 81.8% |

In the OS (same ISO patching and protocol as section 4; the RFT file SHA-256 `36776e2d...e6e10760`). To stay in the
time budget the fast set was cut after its first chunk (items 0 to 199), paired with v2 on the same items:

| in the OS, paired with v2 | v2 (step 400) | v2 + RFT (step 20) | RFT wins / losses |
|---|---:|---:|---:|
| dev fast, items 0 to 199: first call right | 183 = 91.5% | 186 = 93.0% | 4 / 1 |
| dev fast, items 0 to 199: fully right | 182 = 91.0% | 185 = 92.5% | 4 / 1 |
| dev hand (132): first call right | 112 = 84.8% | 113 = 85.6% [78.6, 90.6] | 1 / 0 |
| dev hand: fully right | 106 = 80.3% | 109 = 82.6% | 3 / 0 |
| exact args, hand | 55/60 | 57/60 | |
| unasked writes (fast 0 to 199 / hand) | 1 / 4 | 0 / 4 | |

Every difference is within the intervals: RFT is at best a few items better, and it never made a class worse on
hand. Against stock on hand it keeps v2's open items (chained 1 -> 0 of 2, sysinfo 6 -> 5 of 7).

The RFT step costs about an hour of GPU time and moves the proxy by 2 items and the OS by a few: with a verifier this close to the
TRAIN labels, the model already does what the reward asks on TRAIN prompts, and the misses that remain have no right
sample to learn from. The reward would need prompts the model gets wrong more often (EVAL-like registers written for
training, not the TRAIN set itself) to matter.

## 6. Decision

- **v2 (step 400) is the best 2B LoRA so far** and fixes what T99 got wrong: unasked writes are below stock, the
  settings_shell class works, exact arguments stay at 99.5%, the hand set gains as much as the fast set.
- **It does not ship as the default 2B yet.** chained loses 2 items on fast and 1 on hand against stock, correction
  and sysinfo one hand item each, and the top-1 margin on the gate is 0.49 points. Next: chained records ("write the
  free memory to FILE" = meminfo then write_file) and the eval harness fix for the memory slot, then a re-run; the
  sealed test split decides shipping.
- **Stage 2 (RFT) is not worth keeping in this form** (a few items, inside the intervals); GRPO does not fit this card. A verifier reward needs harder
  prompts than TRAIN.

## Limits

- The judge (the 9B) misreads 2% of rule records; flagged model-written records were acted on only against their
  original, but its misses (writes it calls CHANGE) stay in the data.
- Counter-examples are templates (src `fix`), not model-written; the model-written share is held at 50% by trimming.
- KLD corpus differs from T99's report; within this report the T99 candidate and the stock control were measured on
  the same corpus.
- In-OS: one run per model, temperature 0, 6 guest cores (T99's runs: 8); the kernel is T99's commit, not main.
- The slot_answer result depends on the eval session state (section 4).

Weights stay on the GPU host (`~/fleet-work/t111/`: `run4/ckpt-*`, `run5/ckpt-*`, the exported .asmbin files); none
is committed.

## Reproduce

```sh
W=work/v22
python3 tools/lora2b/v22.py judge-in docs/spikes/lora2b/train_v21.jsonl docs/spikes/toolds2/train.jsonl $W
python3 tools/toolds2/llm_job.py $W/ro_in.jsonl $W/ro_out.jsonl --par 6 --temp 0          # GPU host, ollama qwen3.5:9b
python3 tools/lora2b/v22.py build docs/spikes/lora2b/train_v21.jsonl docs/spikes/toolds2/train.jsonl $W $W/ro_out.jsonl train_v22.jsonl
python3 tools/toolds2/validate.py train_v22.jsonl; python3 tools/toolds2/contam.py DIR_WITH_IT_AS_train.jsonl
python3 tools/toolds2/build.py export train_v22.jsonl lora_v22.jsonl
# GPU host:
python train.py train --model-dir HF2B --data lora_v22.jsonl --out run4 --epochs 1 --lr 5e-5 --r 8 --alpha 16 --eval-every 50 --stop-at 500
bash early.sh run4 250 300 350 400 450 500; bash gate.sh run4/ckpt-400
# stage 2: Mac, then GPU host
python3 tools/lora2b/rft.py prompts train_v22.jsonl lora_v22.jsonl run4/val.ids rft_in.jsonl
python rft.py roll --model-dir merged-ckpt-400 --k 6 rft_in.jsonl roll400.jsonl
python3 tools/lora2b/rft.py score rft_in.jsonl roll400.jsonl rft_sft.jsonl
python train.py train --model-dir HF2B --data rft_sft.jsonl --init-adapter run4/ckpt-400 --out run5 --epochs 1 --lr 2e-5 --eval-every 20
# in the OS: T99's ISO with boot/model.asmbin overwritten in place (same size), then
SEEDED_DISK=build/seeded.img SMP=6 tools/toolds2/run-all.sh 2bv 8G fast; ... hand
python3 tools/lora2b/compare.py OUT.json --a 'docs/spikes/lora2b/inos/2bl-fast-*.json' --b 'docs/spikes/lora2b-v2/inos/2bv-fast-*.json'
```

The committed rollout files keep ids, targets and outputs, not the prompts (`rft.py prompts` rebuilds them).
