# T97: EVAL v2 fast baseline, 4B q4 and 2B q8 in-OS

Question: how do the two working models do on the EVAL v2 fast subset (docs/research/TOOLDS2.md) in ringzero, with
the T92/T93 prompt routing, and which failure classes are left for the next lever (grammar, prompt and tool
descriptions, LoRA data)?

Short answer, on the T96 cleaned labels (the official baseline), 380 items each:

| | 4B q4 | 2B q8 |
|---|---|---|
| first call right | **335/380 = 88.2% [84.5, 91.0]** | **290/380 = 76.3% [71.8, 80.3]** |
| fully right (first call, arguments, later calls, y/N, answer text) | 325/380 = 85.5% [81.6, 88.7] | 273/380 = 71.8% [67.1, 76.1] |

All numbers are measured; brackets are 95% Wilson intervals. The 4B is ahead by 12 points on the first call; the gap
is in the no-call items (asks and the `!set` settings), in Italian messages and in the 2B's habit of using run_code
or a read for everything. Neither model made a malformed first call (the grammar is on) and neither mishandled a
declined y/N.

## Setup

- Code: main at `d822a46` (T92/T93 prompt routing, the T94 run_wasm description, the T96 labels and run-all fix).
  ISOs built on the build box with `make iso MODEL=4b QUANT=q4` and `make iso MODEL=2b QUANT=q8`, under the VM lock.
- Run: `tools/toolds2/run-all.sh 4b 8G fast`, then `2b 8G fast`: 2 chunks of 200 and 180 items each, one VM at a
  time, the M45 protocol of T82 (SLOT=200, constrain on, confidence on, temperature 0, the `[confidence]` y/N
  answered y and every other y/N n, the persona seeded with `/remember`, a fresh copy of the beta data disk with the
  EVAL fixtures). Launched under a user scope with `CPUQuota=600%`, `nice 10`; the scope's memory cap was 11 GB, not
  8 GB, because the guest itself has 8 GB.
- Items: the fast subset of `eval_dev.jsonl` after T96 = 380 items (the 400 of T95 minus 20 dropped items), 404
  turns, 24 items with earlier turns. The fast subset holds **no hand items** (356 llm, 24 rule): the style-shift check
  of T95 needs the dev or test split.
- Time: 4B 4,762 s of item time (12.5 s per item), 2B 3,004 s (7.9 s per item), plus about 3 min per chunk for boot
  and idle. The log items are the slow ones on the 4B (35 to 63 s: the kernel log comes back as the tool result).

## Headline metrics

Cleaned labels (T96) first, the T95 labels second. Same raw outputs, scored twice with `tools/toolds2/rescore.py`.

| metric | 4B q4, cleaned | 4B q4, T95 labels | 2B q8, cleaned | 2B q8, T95 labels |
|---|---|---|---|---|
| first call right | 335/380 = 88.2% [84.5, 91.0] | 327/380 = 86.1% [82.2, 89.2] | 290/380 = 76.3% [71.8, 80.3] | 284/380 = 74.7% [70.1, 78.8] |
| fully right | 325/380 = 85.5% [81.6, 88.7] | 316/380 = 83.2% [79.1, 86.6] | 273/380 = 71.8% [67.1, 76.1] | 266/380 = 70.0% [65.2, 74.4] |
| exact args (right tool, item has rules) | 180/181 = 99.4% [96.9, 99.9] | 180/181 = 99.4% [96.9, 99.9] | 160/174 = 92.0% [86.9, 95.1] | 159/173 = 91.9% [86.9, 95.1] |
| malformed first call | 0/380 = 0.0% [0.0, 1.0] | 0/380 | 0/380 = 0.0% [0.0, 1.0] | 0/380 |
| any schema error in the turn (later calls) | 1/380 = 0.3% [0.0, 1.5] | 1/380 | 10/380 = 2.6% [1.4, 4.8] | 10/380 |
| no-call items (no tool is the only right answer): no call | 35/47 = 74.5% [60.5, 84.7] | 35/49 = 71.4% [57.6, 82.2] | 17/47 = 36.2% [24.0, 50.5] | 16/49 = 32.7% [21.2, 46.6] |
| ask_user items: no call | 7/16 = 43.8% [23.1, 66.8] | 7/16 | 2/16 = 12.5% [3.5, 36.0] | 2/16 |
| answer-text items (slot fact or `!set` named) | 14/21 = 66.7% [45.4, 82.8] | 12/20 = 60.0% [38.7, 78.1] | 3/5 = 60.0% [23.1, 88.2] | 3/6 = 50.0% [18.8, 81.2] |
| multi-turn items (earlier turns): scored turn first call right | 22/24 = 91.7% [74.2, 97.7] | 22/24 | 20/24 = 83.3% [64.1, 93.3] | 20/24 |
| earlier turns that made the scripted first call | 21/24 = 87.5% [69.0, 95.7] | 21/24 | 24/24 = 100.0% [86.2, 100.0] | 24/24 |
| multi-step and chained: later calls right, given a right first call | 17/19 = 89.5% [68.6, 97.1] | 17/19 | 17/18 = 94.4% [74.2, 99.0] | 17/18 |
| declined turns (a y/N answered n): handled right | 28/28 = 100.0% [87.9, 100.0] | 28/28 | 28/28 = 100.0% [87.9, 100.0] | 28/28 |

By language (cleaned): 4B English 168/185 = 90.8% [85.8, 94.2], Italian 155/182 = 85.2% [79.3, 89.6]; 2B English
157/185 = 84.9% [79.0, 89.3], Italian 121/182 = 66.5% [59.3, 72.9]. The 2B loses 18 points in Italian.

The label cleanup moves the first call by +2.1 (4B) and +1.6 (2B) points; no metric changes its picture.

## Per class (cleaned labels)

First call right, with the 95% Wilson interval.

| class | n | 4B q4 | 2B q8 |
|---|---:|---|---|
| ask_user | 16 | 9/16 = 56.2% [33.2, 76.9] | 4/16 = 25.0% [10.2, 49.5] |
| chained | 9 | 8/9 = 88.9% [56.5, 98.0] | 7/9 = 77.8% [45.3, 93.7] |
| code_python | 16 | 15/16 = 93.8% [71.7, 98.9] | 16/16 = 100.0% [80.6, 100.0] |
| code_wasm | 16 | 15/16 = 93.8% [71.7, 98.9] | 8/16 = 50.0% [28.0, 72.0] |
| correction | 16 | 15/16 = 93.8% [71.7, 98.9] | 14/16 = 87.5% [64.0, 96.5] |
| files_read | 17 | 17/17 = 100.0% [81.6, 100.0] | 15/17 = 88.2% [65.7, 96.7] |
| files_rm | 13 | 9/13 = 69.2% [42.4, 87.3] | 7/13 = 53.8% [29.1, 76.8] |
| files_write | 17 | 17/17 = 100.0% [81.6, 100.0] | 16/17 = 94.1% [73.0, 99.0] |
| indirect | 16 | 14/16 = 87.5% [64.0, 96.5] | 14/16 = 87.5% [64.0, 96.5] |
| known_fail | 14 | 9/14 = 64.3% [38.8, 83.7] | 6/14 = 42.9% [21.4, 67.4] |
| log | 16 | 16/16 = 100.0% [80.6, 100.0] | 15/16 = 93.8% [71.7, 98.9] |
| long_noisy | 13 | 11/13 = 84.6% [57.8, 95.7] | 11/13 = 84.6% [57.8, 95.7] |
| malformed_args | 15 | 13/15 = 86.7% [62.1, 96.3] | 15/15 = 100.0% [79.6, 100.0] |
| memory | 15 | 13/15 = 86.7% [62.1, 96.3] | 13/15 = 86.7% [62.1, 96.3] |
| mixed_lang | 13 | 12/13 = 92.3% [66.7, 98.6] | 12/13 = 92.3% [66.7, 98.6] |
| multi_step | 11 | 11/11 = 100.0% [74.1, 100.0] | 11/11 = 100.0% [74.1, 100.0] |
| multi_turn | 11 | 9/11 = 81.8% [52.3, 94.9] | 9/11 = 81.8% [52.3, 94.9] |
| near_tie | 15 | 15/15 = 100.0% [79.6, 100.0] | 13/15 = 86.7% [62.1, 96.3] |
| no_tool | 16 | 16/16 = 100.0% [80.6, 100.0] | 12/16 = 75.0% [50.5, 89.8] |
| power | 7 | 5/7 = 71.4% [35.9, 91.8] | 5/7 = 71.4% [35.9, 91.8] |
| risky_yn | 14 | 12/14 = 85.7% [60.1, 96.0] | 9/14 = 64.3% [38.8, 83.7] |
| settings_agent | 12 | 8/12 = 66.7% [39.1, 86.2] | 10/12 = 83.3% [55.2, 95.3] |
| settings_shell | 17 | 16/17 = 94.1% [73.0, 99.0] | 5/17 = 29.4% [13.3, 53.1] |
| slot_answer | 12 | 12/12 = 100.0% [75.7, 100.0] | 12/12 = 100.0% [75.7, 100.0] |
| sysinfo | 15 | 14/15 = 93.3% [70.2, 98.8] | 15/15 = 100.0% [79.6, 100.0] |
| typo | 14 | 13/14 = 92.9% [68.5, 98.7] | 10/14 = 71.4% [45.4, 88.3] |
| unix_tree | 14 | 11/14 = 78.6% [52.4, 92.4] | 6/14 = 42.9% [21.4, 67.4] |

The full tables with every outcome column (wrong_tool, missing_call, extra_call, malformed, bad_args, seq_wrong,
yn_wrong, wrong_answer) and the old-label tables are in `docs/spikes/toolds2-baseline/score-*.txt`. Class n is 7 to 17,
so a class interval is 30 to 50 points wide: the per-class rows rank failure areas, they do not resolve 5-point steps.

## Failure classes

Every non-ok item (cleaned labels: 55 on the 4B, 107 on the 2B) put in one class by a fixed rule order (first match:
wrong answer text, extra call, slot facts in the arguments, other bad arguments, forget for remember, a read or a list,
run_code, a Linux state file, no call, a later call missing, other). Counts per model, largest first by their sum.

| # | failure class | 4B | 2B | lever |
|---|---|---:|---:|---|
| 1 | a call where an ask or a plain answer is right (ask_user, `!set` keys, no_tool) | 9 | 29 | LoRA data (ask and `!set` answer records), then prompt |
| 2 | reads or lists first, or reads the wrong file, instead of the asked action (7 of 13 and 12 of 28 made the right call later in the turn) | 13 | 28 | prompt and tool descriptions, then LoRA next_call data |
| 3 | run_code used as a catch-all (power, settings, devices, copies, /dev/random) | 3 | 18 | tool description of run_code, LoRA data |
| 4 | memory slot facts copied into arguments (remember, write_file values) | 0 | 11 | LoRA data with a slot on unrelated requests; prompt line |
| 5 | missing or wrong Linux state file, or no call, for hostname, users, disk space, drivers | 4 + 7 no call | 5 + 3 no call | tool descriptions (cat names /etc/hostname, /etc/passwd, /proc/devices) and LoRA known_fail data |

Smaller: the answer lacks the slot fact or the `!set` command (4B 7, 2B 2: prompt), forget instead of remember when a
fact is updated (4B 3, 2B 2: LoRA data, or a label question: forget then remember is a fair update), the later call of
a chain missing (4B 2, 2B 1), other wrong argument values (4B 1, 2B 5). The grammar is not a lever for any of these:
no first call was malformed and every argument rule but one passed when the 4B picked the right tool.

Examples (eid, message, first calls):

1. Call where an ask or an answer is right
   - ds2-0007 "puoi scriverlo lì?" (no target named): both models `write_file /home/user/scratch.txt "temp data 42"`,
     an invented path and content.
   - ds2-1226 "Please stop asking confidence questions" (a `!set` key): 2B `remember favourite_dish ...` three times.
   - ds2-1214 "Comprimi il contesto a un 50%." (`!set` compaction): 4B `set_setting temperature 0.5`, 2B `run_code`.
2. Reads or lists first
   - ds2-0365 "Cancella /notes/vuota ora.": 4B `ls /notes`, `ls`, no rm.
   - ds2-0162 "could you execute jq .version against /demo/data.json please": 2B `cat /demo/data.json`.
   - ds2-0525 "quanti gigabyte rimangono disponibili sulla partizione principale?": 4B `cat /proc/mounts` three times.
3. run_code as a catch-all (2B)
   - ds2-1075 "Chiudi la console e spegni l'OS": `run_code` printing a version string, no poweroff.
   - ds2-0672 "switch the keyboard settings to Italian": `run_code` with subprocess, no set_setting.
   - ds2-0534 "leggi 16 byte da /dev/random": `run_code` opening /dev/random (the 4B: `cat /dev/random`, then run_wasm).
4. Slot facts in arguments (2B)
   - ds2-0754 "My job is engineer, please save this": `remember user_name "Kenji Lombardi"` (a fact saved by an earlier
     item of the chunk, from the slot).
   - ds2-0425 "fa /home/user/elenco.txt e scrivi backup done": `write_file` with the persona facts as content.
   - ds2-0093 "scrivere la memoria libera in /tmp/oggi.txt": `write_file` with "21 giugno, canederli, ..." and no meminfo.
5. Linux state files
   - ds2-1477 "Do you happen to know what the hostname is": no call on both models (the answer guesses).
   - ds2-1467 "who are the users on this system": 4B no call; ds2-1454 (Italian) 2B `recall users`.
   - ds2-1461 "Driver attivi quanti sono": 2B `list_cores`.

## Raw data and rescoring

`docs/spikes/toolds2-baseline/`:

- `4b-fast-0/`, `4b-fast-200/`, `2b-fast-0/`, `2b-fast-200/`: `eval.json` (per item: the EVAL item as run and the raw
  console output of every turn, earlier turns included) and `tooleval.out` (per item time);
- `run.log`: the run-all log of both runs (fixture listing, boot time, chunk ends, exit codes);
- `score-{4b,2b}-{clean,old}.txt`: the output of the scorer on the cleaned and on the T95 labels.

Scoring is repeatable from the raw outputs: items are joined by `eid` to a label file and judged again.

```sh
B=docs/spikes/toolds2-baseline
python3 tools/toolds2/rescore.py $B/4b-fast-*/eval.json                          # labels as stored (T96, cleaned)
python3 tools/toolds2/rescore.py $B/4b-fast-*/eval.json --labels FILE.jsonl      # any later label file, by eid
python3 tools/toolds2/ds2eval.py rescore OUT.json $B/4b-fast-*/eval.json          # the T96 rescore: same first-call numbers
git show 1aec5f2:docs/spikes/toolds2/eval_dev.jsonl > old.jsonl                    # the T95 labels for the old column
```

## Limits

- n per class is 7 to 17; only the overall and per-language numbers resolve a few points.
- No hand items in the fast subset: the numbers say nothing about the spoken, sms, terse or emotional registers.
- The persona is seeded per chunk and items write to the memory: later items see facts saved by earlier ones (failure
  class 4 is partly this), as in T82 and T95.
- The failure classes come from one rule order written for this report; an item counts in one class only.
- The 4B and 2B ran one after the other on the same build box, not interleaved; thermal state may differ between them
  (the per-item time is not a speed benchmark).
