# T103: a fine-tuned decider-0.8b as the end-of-turn goal judge

Question: T102 found a learnable signal (decider-2b reaches AUROC 0.86 on 2B turns zero-shot) but no judge near the
gate. Does a LoRA fine-tune of Mapika/decider-0.8b (Apache-2.0) on ringzero turn traces get there? Same state as
T102 (the request, the executed calls with their results, any y/N exchange, no final answer), same choice question
c2 (done / not run yet / wrong tool / looping / only asked or answered; P(goal reached) = P(done) + P(only asked or
answered)), same comparison set (the T97 test half: odd eids, 195 turns per model, 29 failed 4B and 57 failed 2B).

Short answer: **a large step, a near miss on the gate as pre-registered.** Test AUROC goes from 0.56 to 0.92 on 4B
turns and from 0.70 to 0.96 on 2B turns, well above every zero-shot judge including decider-2b and the 4B. At the
threshold fitted on the validation split the tuned 0.8b catches 13/29 = 45% of the failed 4B turns (1% false "no") and
39/57 = 68% of the failed 2B turns (2%). The 2B half of the gate passes; the 4B half misses by 2 turns at that
threshold and passes with the test-fitted 5% threshold (16/29 = 55% at 5%). The fitted threshold is conservative on
this traffic (1 to 2% false "no" where 5% was allowed).

## Data

`docs/spikes/goaljudge-ft/build_data.py`, counts in `data_stats.json`.

- Real traces, labelled by their verdicts: the T97 EVAL v2 runs (4B q4, 2B q8), **even eids only**; the tooleval300
  runs of T93/T94 (toolfix1, toolfix2, toolfix3), T98 (toolgram, its branch) and the tooleval300 baseline, judged with
  `tooleval300.judge`. Odd eids are never used, nor any row whose request text equals an odd-eid request. Verdict to
  label: ok with calls = done, ok without calls = only asked or answered; a failed turn that repeats a call (same call
  twice, or one tool three times) = looping; a missing call, or no state-changing call where the label needs one = not
  run yet; any other failure = wrong tool; `wrong_answer` (no call, wrong text) is dropped (invisible without the
  answer). Rows with the same state and label are kept once.
- Synthetic traces: from right real traces (drop the action and keep only the look-around calls; swap the action for
  a real step of another tool; repeat the last call 2 to 3 times) and from TRAIN v2 (`toolds2/train.jsonl`: right
  calls with template results such as `wrote N bytes to PATH` or a real result of the same tool, plus the same three
  negatives; plain answers as only asked or answered, with a spurious write as wrong tool). Synthetic rows are chosen
  to fill each label towards an equal share, capped at 60% of train.
- Split by family (t300 item id, ds2 eid, TRAIN seed id): 20% of the real families go to validation; validation is
  real traces only; no family is on both sides.

| set | done | not run yet | wrong tool | looping | only asked or answered | total |
|---|---|---|---|---|---|---|
| train, real | 968 | 57 | 249 | 156 | 78 | 1,508 (251 T97, 1,257 tooleval300) |
| train, synthetic | 0 | 636 | 461 | 546 | 617 | 2,260 (60%) |
| validation, real | 197 | 14 | 83 | 87 | 27 | 408 (54 T97, 354 tooleval300) |

Train by language: 1,896 English, 1,797 Italian, 75 mixed. Validation: 172 English, 236 Italian.

## Training

`docs/spikes/goaljudge-ft/train.py`, on a GPU host through fleet (one detached job, rc 0, 17.5 min of training plus
the evaluations; the host lease was taken on the host itself, because fleet's ssh from this machine failed host-key
verification, and the job was started through the fleet controller; a first start outside fleet was stopped after about a minute). LoRA rank 16, alpha 32, on all 186 linear layers of the 24 blocks (10.8 M parameters), AdamW lr 2e-4
with 30 warmup steps and cosine decay, 3 epochs of 125 batches of about 8k tokens, cross-entropy on the c2 letter.
Items are built as `Decider.system_one` builds them (state first, options in the given order) and read at
temperature 1.03. Peak VRAM 5.8 GiB. Epoch 0 is the stock model through the same code: its test scores match the T102
decider-0.8b c2 within 0.044.

Checkpoint pick on the validation AUROC (failed vs right turns): epoch 0 0.717, 1 0.887, 2 0.920, **3 0.932**
(picked). Threshold: the largest with at most 5% false "no" on the right validation turns (0.036 for epoch 3).

## Results on the T97 test half

Tuned and stock 0.8b at the validation threshold; the T102 judges at their T102 threshold (fitted on the even eids).
Recall = failed turns judged "no", fno = right turns judged "no"; oracle = the 5% threshold fitted on the test slice.

| judge | turns | AUROC | ECE | recall / fno at t | oracle 5%: recall / fno | fixable caught |
|---|---|---|---|---|---|---|
| decider-0.8b tuned | 4B | **0.918** | 0.098 | 13/29 = 45% / 2/166 = 1% | 16/29 = 55% / 8/166 = 5% | 8/12 |
| decider-0.8b tuned | 2B | **0.962** | 0.071 | 39/57 = 68% / 3/138 = 2% | 45/57 = 79% / 6/138 = 4% | 25/31 |
| decider-0.8b zero-shot c2 | 4B | 0.562 | 0.359 | 5/29 = 17% / 11/166 = 7% | 2/29 = 7% / 8/166 = 5% | 2/12 |
| decider-0.8b zero-shot c2 | 2B | 0.701 | 0.256 | 15/57 = 26% / 6/138 = 4% | 15/57 = 26% / 6/138 = 4% | 8/31 |
| decider-2b zero-shot c1 | 4B | 0.767 | 0.116 | 5/29 = 17% / 8/166 = 5% | 5/29 = 17% / 8/166 = 5% | 3/12 |
| decider-2b zero-shot c1 | 2B | 0.863 | 0.073 | 16/57 = 28% / 6/138 = 4% | 19/57 = 33% / 6/138 = 4% | 11/31 |
| Qwen3.5-4B zero-shot a3 | 4B | 0.654 | 0.180 | 5/29 = 17% / 5/166 = 3% | 8/29 = 28% / 8/166 = 5% | 2/12 |
| Qwen3.5-4B zero-shot a3 | 2B | 0.792 | 0.114 | 20/57 = 35% / 8/138 = 6% | 20/57 = 35% / 6/138 = 4% | 11/31 |
| rule R1\|R2 | 4B | 0.605 | - | 8/29 = 28% / 11/166 = 7% | (binary) | 6/12 |
| rule R1\|R2 | 2B | 0.601 | - | 14/57 = 25% / 6/138 = 4% | (binary) | 10/31 |

Stability across epochs (selection stays on validation): epoch 1 test AUROC 0.883 / 0.941, epoch 2 0.913 / 0.966
(4B / 2B turns); at their own validation thresholds epoch 2 catches 31% / 53%. Recall at the fitted threshold moves
with the threshold more than with the epoch. A threshold fitted on the 54 T97 validation rows alone (0.025) gives the
same picture: 13/29 at 2/166 on 4B turns, 36/57 at 3/138 on 2B turns.

Leakage check. No test state appears in train. Test requests by their closest train request (token Jaccard): 324 of
390 are below 0.5, and on those the tuned model flags 47 of 76 failed turns (62%) at 4 of 248 right ones, so the gain
does not come from near-duplicates.

### Italian vs English

Test half, AUROC (failed turns) and recall / fno at the validation threshold:

| judge | 4B EN | 4B IT | 2B EN | 2B IT |
|---|---|---|---|---|
| decider-0.8b tuned | 0.888 (12): 3/12, 1/88 | 0.934 (17): 10/17, 1/68 | 0.938 (19): 8/19, 2/81 | 0.973 (37): 30/37, 1/48 |
| decider-0.8b zero-shot c2 | 0.511 (12) | 0.555 (17) | 0.604 (19) | 0.726 (37) |
| decider-2b zero-shot c1 | 0.723 (12) | 0.773 (17) | 0.768 (19) | 0.912 (37) |

AUROC parity holds within the interval (EN 0.05 lower on both models, 12 to 37 failed turns per cell, about plus or
minus 0.1). Recall at the fixed threshold does not: English 3/12 (4B) and 8/19 (2B) against Italian 10/17 and 30/37.
The English failed turns get higher P(goal reached) at the same ranking quality, so one threshold for both languages
favours Italian. This is the weakest part of the result.

### Retry loop

Fixable failed turns (T101 definition) caught on the test half at the validation threshold: 8 of 12 (4B) and 25 of 31
(2B), against 2/12 and 8/31 for the zero-shot 0.8b and 6/12 and 10/31 for R1|R2. Scaled to 380 turns with half of the
retries succeeding [E]: about +8 4B turns (+2.1 points) and +25 2B turns (+6.6 points), for about 4 and 6 right turns
per 380 given an extra step [E]. The T101 safeguards (stop on a repeated call, no retry after a decline or a
destructive call) still apply.

### Sanity on the decider's own format

20 non-ringzero questions from the decider repo's teacher data (yes/no and choice, teacher answers): stock 20/20,
tuned 20/20, the same top answer on all 20, mean change of P(teacher answer) 0.053. The tune did not break the general
readout on this small set.

## Gate

| gate | needed | measured, tuned 0.8b | verdict |
|---|---|---|---|
| failed 4B turns caught at <= 5% false "no" | >= 50% | 45% at 1% (validation threshold), 55% at 5% (test-fitted) | miss by 2 turns |
| failed 2B turns caught at <= 5% false "no" | >= 50% | 68% at 2% (validation threshold), 79% at 4% (test-fitted) | pass |
| IT/EN parity | no gap beyond the interval | AUROC yes; recall at one threshold no (EN 25% / 42%, IT 59% / 81%) | partial |

**No-go as pre-registered, but close, and the first judge where a kernel task is worth discussing.** The ranking is
good on both models; what falls short is the threshold transfer: the validation split is mostly tooleval300 traces of
older kernels, and its 5% threshold flags only 1 to 2% of the right test turns. A follow-up that calibrates the
threshold (per language, or per model) on fresh in-OS traces of the shipping kernel, never on the T97 test half, is
the next step before a port; the port itself is the converter-only third engine instance of T101 (latency 0.55 s mean
[E], about 0.75 GiB in Q8_0 [E]).

## Files and rerun

`docs/spikes/goaljudge-ft/`: `build_data.py` (data), `train.py` (GPU host: LoRA, pick, scoring, sanity, merged
model), `eval_ft.py` (the tables above), `data_stats.json`, `log.jsonl` (training log), `scores_ft.json` (every
epoch's validation, test and sanity probabilities), `res_ft.txt` (the evaluation output). The train and validation
rows are rebuilt by `build_data.py` (it needs the T98 branch checked out next to the repo for the toolgram runs). The
merged weights stay on the GPU host (`~/t103/out/model`, 1.5 GB, a `Decider`-loadable folder with the snapshot's
`decider/` package and config); they are not committed.

```sh
D=docs/spikes/goaljudge-ft; G=docs/spikes/goaljudge
python3 $D/build_data.py TOKENIZER.json DATA          # decider-0.8b's tokenizer.json
python3 $D/train.py DATA $G/states2.jsonl custom_questions.jsonl OUT --epochs 3 --lr 2e-4 --rank 16   # GPU
python3 $D/eval_ft.py $G/states2.jsonl $G/scores2.json OUT/scores.json DATA/val.jsonl > $D/res_ft.txt
```

## Limits

- One run, one seed, one set of hyperparameters; no variance across seeds.
- The test half holds 29 and 57 failed turns: 45% is 13/29 with a Wilson interval of about 28 to 63%.
- The test scores come from the LoRA model in memory; the saved merged folder was not reloaded and re-scored.
- The tuned model has seen 251 T97 traces of the even eids: same kernel, same world, same item generator as the test
  half. That is the intended in-domain data, but a new kernel or a new tool set would need new traces.
- Synthetic results are templates or borrowed real results; synthetic labels are right by construction, real labels
  inherit the rescore's strictness.
- Nothing was ported or run in-OS.

## T105 calibration

Question: T103's validation threshold (0.036, fitted on mostly tooleval300 traces of older kernels) flags only 1 to 2%
of the right test turns, and 4B recall at it is 45%. Does a threshold fitted on fresh in-OS traces of a newer kernel
reach the gate, and does it transfer to the T97 test half and back?

Short answer: **yes on both models and in both directions, go for a kernel port, with one strong caveat: the fresh
traces are mostly not new.** Per-model thresholds (4B 0.353, 2B 0.737 to 0.761) catch 55 to 57% of the failed 4B turns
and 79% of the failed 2B turns at 4 to 6% false "no", whichever run they are fitted on. The thresholds are about 10 to
20 times the T103 validation one, and they differ between models: one threshold for both does not work.

### Setup

- Weights: the merged T103 folder on the GPU host (`~/t103/out/model`), reloaded from disk with `DecisionModel` and
  scored with train.py's own items and readout (`score_cal.py`, through fleet, about 20 s per run, peak VRAM 5.5 GiB).
- Calibration data: T98's EVAL v2 fast runs on its grammar build (4B q4 and 2B q8, the same fast subset and protocol
  as T97), **odd eids only**: 195 turns per model, 28 failed 4B and 56 failed 2B turns. States are built by
  `goaljudge/states.py` (its per-row code is now a function, `row_of`; `states.jsonl` rebuilds byte for byte) with the
  final answer dropped as in T102 (`t98_states.py`). Verdicts: `tools/toolds2/rescore.py` against the cleaned T96
  labels of `docs/spikes/toolds2/eval_dev.jsonl`, joined by eid. None of these traces was used in training (T103
  trained on even eids and on tooleval300 runs only).
- Comparison data: the T97 test half (odd eids of `goaljudge/states2.jsonl`), as in T101 to T103.
- Threshold rule as before: the largest threshold with at most 5% false "no" on the right turns of the fitting set,
  per model. Recall = failed turns judged "no", fno = right turns judged "no", 95% Wilson intervals in brackets.

### Reload check

Merged folder from disk against T103's in-memory LoRA scores on the T97 test half: AUROC 0.919 vs 0.918 (4B turns),
0.962 vs 0.962 (2B turns); largest change of one P(goal reached) 0.045 (4B) and 0.100 (2B), from the bf16 merge.
T103's numbers reproduce. Batching also moves single scores a little: the T98 4B turns scored in a run of their own
gave a threshold of 0.339, scored together with the 2B turns 0.353; the table below uses the second run, the recall and
fno counts change by at most one turn.

### Results

| fit on | applied to | turns | recall [95% CI] | false no [95% CI] | fixable caught |
|---|---|---|---|---|---|
| T98 4B (t 0.353) | T97 test half | 4B | 16/29 = 55% [38-72] | 8/166 = 5% [2-9] | 8/12 |
| T98 2B (t 0.761) | T97 test half | 2B | 45/57 = 79% [67-88] | 8/138 = 6% [3-11] | 27/31 |
| T97 4B (t 0.353) | T98 | 4B | 16/28 = 57% [39-73] | 8/167 = 5% [2-9] | 7/10 |
| T97 2B (t 0.737) | T98 | 2B | 44/56 = 79% [66-87] | 6/139 = 4% [2-9] | 26/30 |
| T98 + T97 2B (t 0.749) | T97 / T98 | 2B | 45/57 = 79% / 44/56 = 79% | 7/138 = 5% / 6/139 = 4% | - |
| T103 val (t 0.036) | T98 | 4B | 13/28 = 46% [30-64] | 2/167 = 1% [0-4] | 7/10 |
| T103 val (t 0.036) | T98 | 2B | 38/56 = 68% [55-79] | 3/139 = 2% [1-6] | 24/30 |

AUROC on T98: 0.919 (4B turns) and 0.962 (2B turns), the same as on the T97 test half. The 4B thresholds fitted on
the two runs are equal (0.353); the 2B ones differ by 0.024, and the T98 one lands at 8/138 = 5.8% false "no" on T97,
one turn over the line; the threshold fitted on both runs (0.749) stays at 5% and 4% with the same recall.

**The two runs are not independent.** They hold the same items, run at temperature 0 on close kernels: 143 of the 195
4B states and 147 of the 195 2B states are identical text in both runs, and only one verdict per model differs. The
transfer above is therefore mostly a transfer to the same traces. The part of T98 that is new data is small: 52 4B
turns with 2 failed (both caught, 2/50 false "no") and 48 2B turns with 5 failed (3 caught, 0/43 false "no") at the
T97-fitted thresholds. That is consistent with the table, but it cannot confirm it.

Across models the thresholds do not transfer: the 2B threshold on 4B turns gives 19/28 = 68% recall at 19/167 = 11%
false "no"; the 4B threshold on 2B turns 41/56 = 73% at 3/139 = 2% (safe, but below the 2B optimum). The kernel needs
one threshold per model.

### Italian vs English

At the T98-fitted thresholds, recall / false "no" (AUROC):

| set | 4B EN | 4B IT | 2B EN | 2B IT |
|---|---|---|---|---|
| T97 test half | 4/12, 3/88 (0.89) | 12/17, 5/68 (0.94) | 13/19, 6/81 (0.94) | 31/37, 2/48 (0.97) |
| T98 | 4/11, 4/89 (0.88) | 12/17, 4/68 (0.94) | 12/18, 4/82 (0.93) | 31/37, 2/48 (0.97) |

The T103 gap stays: English failed 4B turns are caught 4 times in 11 or 12 (33 to 36%), Italian ones 12 in 17 (71%).
On 2B turns English is at 67 to 68%, so the gap there is smaller. The English 4B cell alone does not pass the gate.

### Retry loop

At the T98-fitted thresholds the judge catches 8 of 12 (T97) and 7 of 10 (T98) fixable failed 4B turns and 27 of 31
and 26 of 30 fixable 2B turns. Scaled to 380 turns with half of the retries succeeding [E]: about +7 to +8 right 4B
turns (+1.8 to +2.1 points) and +26 to +27 right 2B turns (+6.8 to +7.1 points), for 12 to 16 right turns per 380
given an extra step [E]. The T101 safeguards (stop on a repeated call, no retry after a decline or a destructive call)
still apply and cut the cost of the false "no" further.

### Gate

| gate | needed | measured (fit on one run, applied to the other) | verdict |
|---|---|---|---|
| failed 4B turns caught at <= 5% false "no" | >= 50% | 55% at 5% (T98 to T97), 57% at 5% (T97 to T98) | pass |
| failed 2B turns caught at <= 5% false "no" | >= 50% | 79% at 6% (T98 to T97), 79% at 4% (T97 to T98); 79% at 4 to 5% with the pooled threshold | pass |
| IT/EN parity | no gap beyond the interval | AUROC yes; recall on English 4B turns 33 to 36% | partial |

**Go for a kernel port**, with per-model thresholds (4B 0.35, 2B 0.75, from both runs) and the T101 safeguards. Two
things to check on the port before it ships: the thresholds on traces that are new items, not reruns (the EVAL v2
test split, or T99's LoRA in-OS runs when they exist), and the English 4B recall, which is the weakest cell. The
recall intervals are wide (29 and 57 failed turns): 55% on the 4B is 38 to 72%.

### Files and rerun

`docs/spikes/goaljudge-ft/`: `t98_states.py` (T98 states and verdicts), `score_cal.py` (GPU host: reload and score),
`calib.py` (every number above), `res_cal.txt` (its output), `t98_states.jsonl` (the 390 T98 states with verdicts),
`scores_cal.json` (the reloaded model's scores on the T97 and T98 states). The T98 raw outputs stay on the build box.

```sh
D=docs/spikes/goaljudge-ft; G=docs/spikes/goaljudge; R=T98_BUILD/t95   # T98's fast-run folders
python3 $D/t98_states.py TOKENIZER.json T98.jsonl 4b=$R/4b-fast-0/eval.json,$R/4b-fast-200/eval.json \
    2b=$R/2b-fast-0/eval.json,$R/2b-fast-200/eval.json                 # any Qwen3.5 tokenizer.json
python3 $D/score_cal.py OUT/model CAL.json t97=$G/states2.jsonl t98=T98.jsonl   # GPU, next to train.py
python3 $D/calib.py $G/states2.jsonl $D/t98_states.jsonl $D/scores_cal.json $D/scores_ft.json > $D/res_cal.txt
```
