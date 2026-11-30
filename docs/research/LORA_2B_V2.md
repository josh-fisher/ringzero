# T111: 2B tool-call LoRA v2 (data fixes, then RL with our verifier)

Status: **stopped at stage 1, before any model ran.** The data fixes are written and checked offline; the GPU jobs
could not start. Nothing was trained, no in-OS run was made, nothing ships.

## Why it stopped

- The preferred GPU host refused every fleet job (three tries: the read-only judge, a directory listing, `echo`) with
  a user service manager error on the host side, before the command ran. This needs a fix on that host, not here.
- The other GPU host and the build box present SSH host keys that no longer match the known ones. That is not
  bypassed: whoever owns those machines has to confirm the new keys first.

With no GPU host, stage 1 (judge, retrain, M7 gate, in-OS) and stage 2 (rollouts for rejection sampling or DPO)
cannot run. The rule "stop after three failures" applies.

## What T99 taught that it should not (found in TRAIN v2.1)

Read in `docs/spikes/lora2b/train_v21.jsonl` (9,817 records), by regressed class:

- **Unasked writes.** Model-written rewrites turned requests into questions while keeping the write as the label:
  "dimmmi se l'hostname è devbox", "potresti dirmi qual è l'hostname?", "mi puoi indicare se per caso la macchina si
  chiama rz-test" all train `write_file /etc/hostname`; "mi sai dire il contenuto di /tmp/result.txt" trains a
  `write_file`; "Please tell me my hboby again" trains `forget`. A keyword scan finds 54 such records; it misses
  phrasings, so the check is a blind judge (below), not the scan.
- **settings_shell.** Seven rewrites name a `!set` key the message has nothing to do with ("play list songs by
  name" and "display current playlist" train `!set think on`). Every shell setting with a value has one value in all
  of TRAIN (seed 7, rounds 15, slot 0 or 400, compact 50), so "set the random seed to 1234" was never seen.
- **Exposure.** The M7 gate stops the gentle recipe near step 300, about 1,400 records, so a class with 2.8% of
  TRAIN (settings_shell) is seen about 40 times, against about 540 `set_setting` targets in the full set.
- **multi_step.** A folder plus a file in it: 12 records start with `mkdir`, 106 records of the class are copies
  (cat then write_file).
- **slot_answer.** All 166 TRAIN answers contain the slot value; the class is small (1.7%).

## TRAIN v2.2 (`tools/lora2b/v22.py`)

- **Read-only judge** (to run on a GPU host): every record whose trained output changes something (write_file, rm,
  mkdir, set_setting, remember, forget, reboot, poweroff) goes to the 9B blind, 8 per prompt: CHANGE or READ.
  4,869 items in 609 prompts (1,833 model-written, 1,898 rule records as the judge's false-flag control, 1,138
  originals of v2.1 rewrites). A model-written record is flagged only when the judge says READ on it and CHANGE on its
  original. Flagged records become read-only counter-examples where the read is clear (a path in the message: `cat`,
  or `ls` for a folder; the hostname: `cat /etc/hostname`), otherwise they go back to their rule text or are dropped.
- **settings_shell**: the 7 mismatched rewrites are dropped.
- **Counter-examples** (templates, src `fix`, never EVAL phrasings): 430 written, 412 kept after the leak check:
  136 settings_shell (settings ringzero does not have, and shell settings with varied values), 85 terse read-only
  system questions (a read tool), 50 thanks after a file was read (no call), 70 multi_step (mkdir, then the file),
  41 slot answers that name the fact, 30 mistyped read commands (cat).
- Rule records are trimmed, most template-like first, to keep at least 50% model-written.

Offline dry build (judge output replaced by "all CHANGE", so no flags; the real numbers need the judge): 10,176
records, 50.1% model-written, validator 0 failing of 9,852 calls, contamination check 0 hard leaks against EVAL and
tooleval300.

## Next, when a GPU host is back

1. Judge: `llm_job.py ro_in.jsonl ro_out.jsonl --par 6 --temp 0` (about 13 min [E] at T99's speed), then
   `v22.py build docs/spikes/lora2b/train_v21.jsonl docs/spikes/toolds2/train.jsonl W ro_out.jsonl train_v22.jsonl`,
   validate.py and contam.py.
2. Train lr 5e-5, rank 8, eval and checkpoint every 50 steps, drift.sh on each, keep the last checkpoint inside M7
   (KLD <= 0.04, top-1 >= 92%) with the best TRAIN validation, gate.sh, in-OS dev fast and hand against stock and
   T99 on one commit.
3. Stage 2 only if stage 1 passes: rejection-sampling fine-tune from TRAIN prompts, rollouts with HF on the GPU host,
   reward from the rescore rules.

## Reproduce (offline part)

```sh
python3 tools/lora2b/v22.py judge-in docs/spikes/lora2b/train_v21.jsonl docs/spikes/toolds2/train.jsonl W
```
