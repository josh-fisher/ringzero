# T119: the sealed test split for 0.1.2, stock against the systemist LoRAs (2B and 4B)

One run of the sealed EVAL v2 test split (`docs/spikes/toolds2/eval_test.jsonl`, 722 items after the T96 cleanup,
SHA-256 `8d3aece1...d24385e`, checked by `run-all.sh` before every chunk). The split was never used before this
task, nothing was tuned on it, and every arm runs once: no rerun, whatever the result.

## Protocol (written before the runs)

- In the OS, T97/T111's protocol: `tools/toolds2/run-all.sh MODEL 8G test` (SLOT 200, grammar on, confidence on,
  temperature 0, the `[confidence]` y/N answered y and every other y/N n, `/clear` per item, the fixtures on the
  seeded data disk, 6 guest cores, chunks of 200 items, one VM at a time under the VM lock).
- **2B q8**: one ISO for all three arms, T99's LoRA-arm ISO (the base T111 and T118 patched), with
  `boot/model.asmbin` (offset 667,043,840, 2,015,746,176 bytes) overwritten by each model file. Checked by hash: the
  bytes outside the extent are identical for the three ISOs, and the extent hashes to
  - stock: `qwen35-2b-q8_0-v3.asmbin`, SHA-256 `9cc4697b...8b44e94`;
  - v2 (T111, step 400): `merged-ckpt-400-q8_0-v3.asmbin`, `2b382359...1a894a51`;
  - v3 (T118, step 300): `merged-ckpt-300-q8_0-v3.asmbin`, `c93492ae...2b9e73d`.
- **4B q4**: two arms, stock and the T117 systemist checkpoint, on one ISO the same way, once T117 has named its
  file.
- Scoring on the Mac with the current `ds2eval.judge` (T116): first call right, fully right (`outcome == ok`), turn
  outcome (`turn_right`), exact args, unasked writes (a change call in an item whose label changes nothing, as
  `tools/lora2b/compare.py`), wrong y/N handling (`yn_wrong`), crashes (a kernel panic, a VM that dies, or an item
  without a result). Wilson 95% CIs on every rate; paired item-level wins and losses with a two-sided exact sign
  test and a paired bootstrap 95% CI of the difference (10,000 resamples of items, seed 119); a per-class table.

### The 2B decision rule (fixed before computing)

Ship **v2** (T111 step 400), unless **both** hold:

1. v3 beats v2 on **turn outcome**: the paired bootstrap 95% CI of (v3 - v2) turn outcome rate over the 722 items
   lies entirely above 0;
2. v3's **unasked writes** on the sealed split are **not higher** than v2's (count of v3 <= count of v2).

Then ship v3. Stock is reported as the reference, not a candidate. A crash in an arm is reported; a v3 crash that
v2 does not have keeps v2.

### The 4B decision rule (fixed before computing, after T117 reported)

T117's in-OS gate missed by one item (hand unasked writes 3 -> 4, fast 8 -> 5, total 11 -> 9; its fast outcome CI
touches 0). That is not a clear fail, so the sealed split decides and both 4B arms run: stock 4B q4 and the systemist
`systemist-4b-q4_0mlp-v4.asmbin` (SHA-256 `c42e1422...1a71bb47`). Ship the **systemist 4B** when **all** hold:

1. the paired bootstrap 95% CI of (systemist - stock) turn outcome over the 722 items excludes 0;
2. total unasked writes on all 722 items are not above stock's (count of systemist <= count of stock);
3. no crash in the systemist arm.

Otherwise ship stock 4B.

## Results: 2B q8

All three arms ran on the build box, one VM at a time, 6 guest cores, chunks of 200: all 722 items have a result in
every arm, every chunk reached the same number of prompts, no kernel panic and no VM failure. Run time: v2 76 min,
v3 70 min, stock 109 min.

| 2B q8, 722 items | stock | **v2 (T111, step 400)** | v3 (T118, step 300) |
|---|---:|---:|---:|
| first call right | 527 = 73.0% [69.6, 76.1] | **645 = 89.3% [86.9, 91.4]** | 638 = 88.4% [85.8, 90.5] |
| fully right | 490 = 67.9% [64.4, 71.2] | **638 = 88.4% [85.8, 90.5]** | 623 = 86.3% [83.6, 88.6] |
| turn outcome | 528 = 73.1% [69.8, 76.2] | **639 = 88.5% [86.0, 90.6]** | 624 = 86.4% [83.7, 88.7] |
| exact args (items with arg rules that got the tool) | 299/320 = 93.4% [90.2, 95.7] | **382/386 = 99.0% [97.4, 99.6]** | 371/377 = 98.4% [96.6, 99.3] |
| unasked writes (464 items whose label changes nothing) | 26 | **20** | 25 |
| wrong y/N handling | 0 | 0 | 0 |
| crashes | 0 | 0 | 0 |

Hand items (122, the style-shift check) against the generated ones, turn outcome: stock 66.4% [57.6, 74.2], v2
87.7% [80.7, 92.4], v3 83.6% [76.0, 89.1] on hand; stock 74.3%, v2 88.0%, v3 86.6% on the 569 model-written
items. Both LoRAs carry their gain to the hand items: no sign of style overfit.

Paired by item (wins / losses of the first arm, two-sided exact sign test, paired bootstrap 95% CI of the difference):

| pair | first call | fully right | turn outcome |
|---|---|---|---|
| v2 vs stock | 144 / 26, p 5e-21, +16.3 pt [+13.0, +19.7] | 170 / 22, p 2e-29, +20.5 pt [+17.0, +24.0] | 137 / 26, p 2e-19, +15.4 pt [+12.0, +18.7] |
| v3 vs stock | 139 / 28, p 7e-19, +15.4 pt [+12.0, +18.7] | 160 / 27, p 3e-24, +18.4 pt [+15.0, +21.9] | 128 / 32, p 8e-15, +13.3 pt [+10.0, +16.6] |
| **v3 vs v2** | 33 / 40, p 0.48, -1.0 pt [-3.3, +1.4] | 33 / 48, p 0.12, -2.1 pt [-4.6, +0.4] | **37 / 52, p 0.14, -2.1 pt [-4.7, +0.6]** |

Per class, turn outcome (first call right in brackets where it differs):

| class | n | stock | v2 | v3 |
|---|---:|---:|---:|---:|
| ask_user | 30 | 10 | 20 | 16 |
| chained | 16 | 7 (12) | 7 | **13** |
| code_python | 30 | 28 (27) | 30 | 28 |
| code_wasm | 30 | 15 (10) | 27 | 28 (27) |
| correction | 30 | 29 (30) | 29 | 29 |
| files_read | 33 | 31 (29) | 32 | 30 (31) |
| files_rm | 22 | 17 (12) | 22 | 21 |
| files_write | 29 | 27 | 28 (29) | 28 (29) |
| indirect | 30 | 26 | 26 | 25 |
| known_fail | 27 | 16 (15) | 21 | 22 |
| log | 30 | 29 | 29 | 29 |
| long_noisy | 25 | 21 (19) | 25 | 23 |
| malformed_args | 25 | 22 (25) | 24 (25) | 21 (23) |
| memory | 27 | 17 (20) | 24 | 19 (20) |
| mixed_lang | 25 | 25 (21) | 25 | 25 |
| multi_step | 24 | 18 (24) | 23 | 22 (24) |
| multi_turn | 23 | 14 | 23 | 22 |
| near_tie | 26 | 17 (18) | 20 (21) | 18 (19) |
| no_tool | 32 | 22 | 24 | **32** |
| power | 15 | 7 | 15 | 15 |
| risky_yn | 26 | 19 (17) | 23 (25) | 24 (25) |
| settings_agent | 27 | 21 (20) | 26 | 26 |
| settings_shell | 29 | 5 (6) | **24** (22) | 15 (18) |
| slot_answer | 27 | 20 (23) | 22 (24) | 25 (27) |
| sysinfo | 31 | 30 | 31 | 31 |
| typo | 25 | 15 (16) | 16 (17) | 17 (18) |
| unix_tree | 28 | 20 (18) | 23 | 20 |

Against stock, on turn outcome no class has more losses than wins for v2; for v3, files_read (2 won / 3 lost),
indirect (0 / 1) and malformed_args (2 / 3). v3 against v2 wins chained (+6), no_tool (+8) and slot_answer (+3), and
loses settings_shell (1 won / 10 lost), memory (0 / 5), ask_user (2 / 6), unix_tree (3 / 6), malformed_args (0 / 3) and
one or two items in eight more classes. That is the same picture as T118 on dev: v3 fixes chained and stops calling
tools on plain questions, and pays for it with settings and vague save/ask requests. On v2, chained first call drops
from 12 to 7 against stock (turn outcome 7 = 7): the T118 regression, still there on the sealed split.

### The 2B decision

| rule | measured | holds |
|---|---|---|
| v3 - v2 turn outcome, paired bootstrap 95% CI above 0 | -2.1 pt [-4.7, +0.6] | no |
| v3 unasked writes not above v2 | 25 vs 20 | no |

**Ship v2** (`merged-ckpt-400-q8_0-v3.asmbin`, SHA-256 `2b382359...1a894a51`). Neither condition holds; v3 is not
better on any total, and the point estimate is below v2 on all three. Against stock, v2 gains +15.4 points of turn
outcome [+12.0, +18.7] and has 6 fewer unasked writes. Release-note numbers for the 2B: turn outcome 73.1% -> 88.5%,
first call right 73.0% -> 89.3%, fully right 67.9% -> 88.4% on the 722 sealed items.

## Results: 4B q4

(pending)
