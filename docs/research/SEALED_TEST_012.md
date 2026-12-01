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

## Results

(pending: filled after the runs)
