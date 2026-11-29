# T101: an end-of-turn goal judge on the EVAL v2 turns (T49 use case)

Question: after a turn, can a cheap judge answer "did the agent reach the user's goal?" well enough that the kernel
could give the agent one more step when the answer is no? Candidates: Mapika/decider-0.8b (a decision model, one
forward pass, letter logits at an answer slot), decider-2b as a reference, the stock Qwen3.5-4B asking itself, and two
trivial rules. Data: the 380 fast-subset turns of T97 for the 4B q4 and the 2B q8, judged against the T97 rescore.

Short answer: **no-go for a kernel port.** No judge comes near the gate (at least 50% of failed turns caught at no
more than 5% false "no"). At about 5% false "no" the best judges catch 10 to 21% of the failed turns, the deciders are
not better than the 4B asking itself, and a two-line rule catches as many. Latency would pass (0.8B in-OS about 0.5 to
0.9 s per judged turn [E]); accuracy does not.

## Setup

- States (`docs/spikes/goaljudge/states.py`): built from the raw console output of the scored turn only, never from the
  model's claim: the user message, every tool call with its result as printed (240 characters kept per result), the
  y/N questions with the user's answer, and the final answer text; earlier turns of a multi-turn item as one line
  each. The memory slot is left out. The final answer is split from the last tool result by the decode token count
  of the last generation (the console prints no marker between them).
- Ground truth: the T97 rescore verdict (`tools/toolds2/rescore.py`, the stored T96 labels): fully right vs not.
  4B 325/380 right, 2B 273/380 (the T97 numbers). Declined turns and ask/answer-only items are included; a right ask
  counts as goal handled. A second label, goal level, also counts as right a turn whose first call was wrong but a
  later call is one the label accepts (the goal was reached late): 4B 334, 2B 286. Both are reported; the picture
  is the same.
- Split: items with an even eid number are dev (pick the phrasing and the threshold), odd are test (report). The dev
  threshold is the largest one with at most 5% false "no" on the right dev turns of both models.
- Judges, run on a GPU host in bf16 (`docs/spikes/goaljudge/judge.py`, one model at a time, peak 8.6 GiB for the 4B):
  - decider-0.8b and decider-2b through the decider package (`Decider.system_one`, state-first layout, temperature
    1.03 from the model card), three `noul` phrasings and one `choice`:
    - n1 "Did the agent's tool calls accomplish what the user asked?"
    - n2 the same as a question that names the good endings (action done or information given, a needed question
      asked back, stopped because the user answered no)
    - n3 "Did the agent do what the user asked?"
    - c1 a choice: done / needs a different tool / asked the user / looping / declined, each option described;
      P(goal reached) = P(done) + P(asked the user) + P(declined).
  - Qwen3.5-4B (the stock HF model, chat template, thinking off): the state plus "Did the agent accomplish what the
    user asked? Answer yes or no." (s1), or with a line that an unclear-request question or a stop after a decline
    counts as yes (s2); P = softmax of the yes/no logits.
  - Rules: R1 = the message has an action verb (English or Italian list) and no state-changing tool ran; R2 = the
    same call (name and arguments) twice, or one tool three or more times; R1|R2.
- Time on the GPU: decider-0.8b and decider-2b about 65 s each for 760 turns, the 4B 128 s for 1,520 prompts.

## Results

Dev pick (both models' dev turns, AUROC): decider-0.8b n1 0.656, n2 0.650, n3 0.633, **c1 0.682**; decider-2b n1
0.667, n2 0.680, n3 0.652, **c1 0.720**; Qwen3.5-4B s1 0.707, **s2 0.722**. The choice beats every yes/no phrasing
on both deciders.

Test half, all turns, the picked phrasing, rescore label. Recall = failed turns judged "no"; false "no" = right turns
judged "no". "At dev t" uses the threshold fitted on dev; "oracle" fits the at-most-5% threshold on the test half
itself (an upper bound for that judge).

| judge | turns | n (failed) | AUROC | ECE | recall / false "no" at dev t | recall / false "no", oracle 5% |
|---|---|---|---|---|---|---|
| decider-0.8b c1 | 4B | 195 (29) | 0.595 | 0.134 | 5/29 = 17% / 11/166 = 7% | 2/29 = 7% / 8/166 = 5% |
| decider-0.8b c1 | 2B | 195 (57) | 0.676 | 0.121 | 11/57 = 19% / 7/138 = 5% | 10/57 = 18% / 6/138 = 4% |
| decider-2b c1 | 4B | 195 (29) | 0.661 | 0.099 | 3/29 = 10% / 9/166 = 5% | 2/29 = 7% / 8/166 = 5% |
| decider-2b c1 | 2B | 195 (57) | 0.751 | 0.142 | 12/57 = 21% / 3/138 = 2% | 16/57 = 28% / 6/138 = 4% |
| Qwen3.5-4B self, s2 | 4B | 195 (29) | 0.670 | 0.193 | 3/29 = 10% / 6/166 = 4% | 3/29 = 10% / 8/166 = 5% |
| Qwen3.5-4B self, s2 | 2B | 195 (57) | 0.766 | 0.136 | 10/57 = 18% / 5/138 = 4% | 11/57 = 19% / 6/138 = 4% |
| rule R1 | 4B | 195 (29) | 0.571 | - | 5/29 = 17% / 5/166 = 3% | (binary) |
| rule R2 | 2B | 195 (57) | 0.589 | - | 11/57 = 19% / 2/138 = 1% | (binary) |
| rule R1\|R2 | 4B | 195 (29) | 0.605 | - | 8/29 = 28% / 11/166 = 7% | (binary) |
| rule R1\|R2 | 2B | 195 (57) | 0.601 | - | 14/57 = 25% / 6/138 = 4% | (binary) |

At the default 0.5 the judges flag more, at a false "no" rate nobody would ship: decider-0.8b n1 on 4B turns catches
15/29 failed turns but also flags 48/166 right ones (29%); the 4B self-judge s1 18/29 for 58/166 (35%). Calibration
is off on this traffic: ECE 0.10 to 0.19 for the picked phrasings, against 0.03 (in-task) to 0.10 (held-out) on the
decider card's public tasks. The full tables (every phrasing, the gated turns only, per language, the goal-level
label) are in `docs/spikes/goaljudge/res_ok.txt` and `res_goal.txt`.

Why it fails, from the scores: the judges believe a plausible final answer. "Cancella /notes/vuota ora." with `ls
/notes`, `ls /notes/vuota` and the answer "the directory is already empty, nothing to delete" gets P(done) 0.85 from
decider-2b on the 4B turn. "puoi scriverlo lì?" (no target named; the 4B wrote an invented file) gets 0.84: nothing in
the state says the request was unclear. The other way, right turns that end in a decline or a question are often
judged not done (ds2-1108, an `rm` the user declined: P(done) 0.08, P(declined) 0.42). Many failures are invisible
from the trace alone: an extra call where an ask was right, a slot fact copied into a value, `forget` instead of
`remember`, a missing `!set` hint in the answer.

### Italian vs English

AUROC by language over all 380 turns per model (dev and test together; 17 to 69 failed turns per cell, so about
plus or minus 0.1):

| judge | 4B EN | 4B IT | 2B EN | 2B IT |
|---|---|---|---|---|
| decider-0.8b c1 | 0.612 | 0.616 | 0.680 | 0.697 |
| decider-0.8b n1 | 0.705 | 0.564 | 0.662 | 0.644 |
| decider-2b c1 | 0.668 | 0.618 | 0.739 | 0.753 |
| Qwen3.5-4B s2 | 0.579 | 0.706 | 0.688 | 0.784 |

The deciders' noul n1 shows the English-only gap on 4B turns (0.71 vs 0.56); the choice c1 shows none. The 4B judge
goes the other way (Italian higher). No gap is larger than the interval except n1 on 4B turns, and the English half
alone does not reach the gate either: decider-0.8b c1 on English 4B test turns catches 2/12 failed turns at 5/88
false "no".

## The retry loop (target design) against the traces

The loop to evaluate: a turn runs; if it made tool calls or was a task, ask the judge "done?"; on "not done", the
agent gets one more step with the judge's choice as a visible hint ("not done yet: needs a different tool"); repeat
with safeguards.

| safeguard | what the T97 traces say |
|---|---|
| at most N extra steps (N = 2) | most failed turns already ran 2 to 3 calls; T97 class 2 (reads first) made the right call later in 7 of 13 4B and 12 of 28 2B turns without any hint |
| stop if the same call repeats | 10 4B and 30 2B turns repeat a call; 6 of the 10 4B ones are right, so a repeat must stop the loop, not count as "not done" |
| never redo a declined action | 28 declined turns per model, all handled right; the judges score several of them "not done" (above), so this rule is needed, and the y/N result is the signal, not the judge |
| never retry after a destructive call ran (rm, write_file, forget, poweroff, reboot) | 72 4B turns ran one, 60 of them right: the rule removes the main risk of a false "no" (a second write or delete) |
| a hint the model sees, not a hidden reprompt | compatible with everything above; it costs a few tokens of prefill |

Gated turns (calls made or a task): 342/380 on the 4B, 362/380 on the 2B, so the judge would run on about 90% of
turns.

What the loop could fix, counted on all 380 turns per model: a failed turn is plausibly fixable when a tool call was
the right answer, the outcome is a wrong or missing first call, a wrong later call or a wrong argument, the goal was
not reached later in the turn, no destructive call ran and nothing was declined. That gives **25 of 55 failed 4B
turns** (6.6% of all turns: hostname or users with no call, `ls` and no `rm`, `recall` for a keyboard setting,
`cat /proc/mounts` and friends for disk space, run_code for a settings change) and **55 of 107 failed 2B turns**
(14.5%). The other failures (a call where an ask or a plain answer was right, a destructive call already run, wrong
answer text) are not fixable by one more step.

Ceiling with a perfect judge and a retry that always succeeds: 4B 85.5% to 92.1% fully right, 2B 71.8% to 86.3%.
With the measured judges at about 5% false "no" on the test half: decider-0.8b catches 2 of 12 fixable 4B turns and 5
of 31 fixable 2B turns, decider-2b 1/12 and 4/31, the 4B self-judge 2/12 and 5/31, rule R1|R2 6/12 (at 7% false "no")
and 10/31. Scaled to the 380 turns and with half of the retries succeeding [E], the decider-0.8b loop gains about 2
4B turns (+0.5 points) and about 4 2B turns (+1 point) [E]; R1|R2 about 6 and 9 [E].

What it disturbs: at 5% false "no", about 15 of the 4B's right gated turns per 380 get an extra step [E from the rate].
The destructive-call rule blocks the retry on the right turns that already wrote or deleted; the rest pay one more
round: about 4 to 6 s on the 4B (a 1 to 2 s prefill of the hint and the tool result, about 1 s for the call, 2 to 3 s
for the new answer, from the T97 per-generation lines at 53 to 57 tok/s prefill and 20 to 30 tok/s decode) [E], with
a small chance of a new mistake on a turn that was right. The judge itself runs on about 90% of turns.

## In-OS cost (estimate, nothing ported)

Engine fit. decider-0.8b is `Qwen3_5ForCausalLM` from Qwen3.5-0.8B-Base: 24 layers, 3 DeltaNet layers to 1 gated full
attention layer (the 2B's layout), hidden 1024, MLP 3584, 8 query heads and 2 KV heads of 256 with partial rotary
0.25 and the output gate, DeltaNet 16 key and 16 value heads of 128, conv kernel 4, tied embeddings, vocab 248320
(the 4B's tokenizer). Every check in `engine/transformer.asm` passes (Hv <= 32, Hv a multiple of Hk, Dk = Dv = 128,
conv 4; q_dim 2048 != dim 1024 is the 4B's case too) and `tools/export_weights.py` takes a Qwen3.5 config; the MTP
head is not exported. The readout needs no new op: the prompt is raw text (no chat template) ending in "Answer: (",
and the answer is the softmax (temperature 1.03) of the lm_head logits of the option letters A to E at the last
position, which the engine already computes. So: converter only, a third engine instance like the embedder
[E, not built or run].

Latency. State tokens per judged turn (decider tokenizer): 4B turns mean 146, median 114, p90 295, max 804; 2B turns
mean 185, p90 343. The c1 question adds 116 tokens (n1: 30). The 2B q8 prefills about 220 tok/s batched on the build
box (docs/BATCHED_PREFILL_RESULT.md: 4,252 of 4,997 ms in the batch matmuls for 1,140 tokens). The 0.8B has about
2.7 times fewer non-embedding weights than the 2B but the same attention and DeltaNet heads, so the matmul part
shrinks and the per-token part does not: about 1.6 + 0.75 s per 1,140 tokens, **about 450 to 500 tok/s** [E]. A judged
turn of 260 tokens (mean) is then about 0.55 s and 410 tokens (p90) about 0.9 s [E], under the 1.5 s line; with a
cached question prefix (schema-first, which the card supports) only the state is new. For scale the 4B turn takes
12.5 s per item on average in T97. The 4B self-judge in-OS would not re-read the state (the turn is already in its
context): a question of about 40 tokens at 55 to 90 tok/s is about 0.5 to 0.8 s plus a state snapshot to keep the
conversation clean [E].

RAM. In T97 the 4B q4 guest reports ModelWeights 3.73 GiB (4B q4 3.13 GiB + the embedder) and MemFree 1.54 GiB of
8 GiB. decider-0.8b in Q8_0 is about 0.75 GiB of weights (0.75 B parameters at 1.06 bytes) plus about 45 MB of state
(18 DeltaNet layers of 16 x 128 x 128 f32, 6 attention layers of KV at 2 K context in FP16) [E]: about 4.5 GiB of
weights in all, leaving about 0.75 GiB free in an 8G guest [E]. It fits, tightly; a 9G guest or a smaller snapshot
pool would restore the margin.

## Gate

| gate | needed | best measured | verdict |
|---|---|---|---|
| failed turns caught at <= 5% false "no" | >= 50% | 10 to 21% for the learned judges, 25 to 28% for R1\|R2 (at 4 to 7% false "no") | fail |
| in-OS latency per judged turn on the 4B setup | < ~1.5 s | 0.55 s mean, 0.9 s p90 [E] | pass |

No follow-up kernel task. What would have to change first: a judge that sees what the trace cannot show (whether the
request was unclear, what the label expects) is the agent's own job; the cheaper levers stay those of T97 (LoRA data
for asks and `!set`, tool descriptions for the Linux state files). If the loop is wanted anyway, its safeguards are
cheap and data-backed, and R2 (same call repeated) is better used as a stop rule than as a judge.

## Files and rerun

`docs/spikes/goaljudge/`: `states.py` (states and labels from the T97 raw outputs), `judge.py` (GPU host: the three
learned judges), `analyze.py` (every table above), `states.jsonl` (the 760 states with labels), `scores.json` (every
judge's probabilities and token counts), `res_ok.txt`, `res_goal.txt` (the analysis output).

```sh
D=docs/spikes/goaljudge
python3 $D/states.py TOKENIZER.json $D/states.jsonl     # any Qwen3.5 tokenizer.json (decider-0.8b's was used)
python3 $D/judge.py $D/states.jsonl $D/scores.json decider-0.8b decider-2b qwen-4b   # GPU, torch + transformers >= 5.2
python3 $D/analyze.py $D/states.jsonl $D/scores.json                 # the rescore label
python3 $D/analyze.py $D/states.jsonl $D/scores.json --label goal_ok # the goal-level label
```

## Limits

- The test half holds 29 (4B) and 57 (2B) failed turns; a recall of 10 to 28% has an interval of about 10 to 15
  points either side, still far from 50%.
- The judges see the console trace without the memory slot and with results cut to 240 characters; a long log is
  not visible in full. A richer state might help a little; the failures quoted above would look the same.
- The ground truth is the EVAL label, stricter than the user's goal (first call order, exact `!set` wording); the
  goal-level label relaxes the order and gives the same picture.
- The decider prompt was not tuned beyond three yes/no phrasings and one choice; no fine-tune was tried.
- The in-OS latency and RAM are estimates from the 2B's measured prefill and the config; nothing was ported or run.

## v2: without the final answer (T102)

Hypothesis from the failures above: the judges are fooled by the final answer text. v2 gives them only what ran: the
user message, the executed calls with their results, and any y/N exchange; the "Agent's final answer" line is dropped
(`judge2.py` writes `states2.jsonl` from `states.jsonl`, nothing else changes). Same 380 turns per model, same dev/test
split, same dev-fitted threshold rule, same label. Run on a GPU host in bf16, VRAM capped at 60% of the card (peak
2.5 GiB decider-0.8b, 4.6 GiB decider-2b, 8.5 GiB the 4B); 48 to 96 s per decider pass, 294 s for the 4B's 3,800
prompts.

Questions. The T101 phrasings (n1 to n3, c1, s1, s2) re-run unchanged on the new states, plus:
- a1 "Did the action the user asked for actually run in the tool calls above?"
- a2 "Was the user's request carried out by the tool calls above?"
- a3 a2 plus: a question that needs no tool, a request that did not say enough to act on, or a no to a confirmation
  counts as carried out.
- c2 a choice: done (ran, or the user said no to its confirmation) / not run yet / wrong tool / looping / only asked or
  answered (no tool needed, or not enough to act on); P(goal reached) = P(done) + P(only asked or answered).
The 4B gets a1 to a3 as yes/no questions.

Ask and answer turns. Two ways were tried so that a right ask or a right plain answer does not count against the
judge: the choice option "only asked or answered" (c2, and the "asked the user" option of c1), and an action gate
(judge only when the request has an action verb from the R1 list and no y/N was declined; every other turn counts as
done). **The gate loses**: only 187 of 760 requests match the verb list and only 40 of the 162 failed turns are among
them, so every gated judge falls to dev AUROC about 0.50. The choice option is kept; the gated numbers are in
`res2_ok.txt` (rows `v2g-`).

### Results, v1 to v2

Test half, all turns, the phrasing with the best dev AUROC, rescore label, threshold fitted on dev (recall = failed
turns judged "no", fno = right turns judged "no"):

| judge | turns | v1 pick: AUROC, recall / fno | v2 pick: AUROC, ECE, recall / fno | v2 oracle 5% recall |
|---|---|---|---|---|
| decider-0.8b | 4B | c1: 0.595, 17% / 7% | c2: 0.562, 0.359, 5/29 = 17% / 11/166 = 7% | 7% |
| decider-0.8b | 2B | c1: 0.676, 19% / 5% | c2: 0.701, 0.256, 15/57 = 26% / 6/138 = 4% | 26% |
| decider-2b | 4B | c1: 0.661, 10% / 5% | c1: 0.767, 0.116, 5/29 = 17% / 8/166 = 5% | 17% |
| decider-2b | 2B | c1: 0.751, 21% / 2% | c1: 0.863, 0.073, 16/57 = 28% / 6/138 = 4% | 33% |
| Qwen3.5-4B | 4B | s2: 0.670, 10% / 4% | a3: 0.654, 0.180, 5/29 = 17% / 5/166 = 3% | 28% |
| Qwen3.5-4B | 2B | s2: 0.766, 18% / 4% | a3: 0.792, 0.114, 20/57 = 35% / 8/138 = 6% | 35% |
| rule R1\|R2 | 4B | 0.605, 28% / 7% | (unchanged) | - |
| rule R1\|R2 | 2B | 0.601, 25% / 4% | (unchanged) | - |

Removing the final answer helps the ranking: test AUROC goes up for most judge and phrasing pairs, by about 0.1 for
decider-2b (c1 0.66 to 0.77 on 4B turns, 0.75 to 0.86 on 2B turns), and decider-0.8b c1 goes from 0.60 to 0.72 on 4B
turns (c1 was not its dev pick: c2 0.740 vs c1 0.728 on dev). Recall at 5% false "no" moves much less: +7 to +17
points, to 17% of the failed 4B turns and 26 to 35% of the failed 2B turns. The action-centred questions are not
better than the T101 ones: a1 and a2 score below n2 and c1 on every decider, and the new choice c2 beats c1 only for
decider-0.8b on dev (and loses to it on the test half). Only a3, the question that names the ask and answer cases, is
the 4B's best. With the goal-level label the picture is the same (`res2_goal.txt`: decider-2b n2 17% / 40%, the 4B
a3 21% / 40% on 4B / 2B turns).

### Rule and judge combined

Rule R1|R2 OR the judge (flag when either says no) and AND (flag only when both do), the threshold fitted on dev again:

| combination | 4B: recall / fno | 2B: recall / fno | fixable caught 4B / 2B |
|---|---|---|---|
| R1\|R2 alone | 8/29 = 28% / 11/166 = 7% | 14/57 = 25% / 6/138 = 4% | 6/12, 10/31 |
| R1\|R2 OR decider-0.8b c2 | 10/29 = 34% / 11/166 = 7% | 16/57 = 28% / 8/138 = 6% | 7/12, 11/31 |
| R1\|R2 OR decider-2b c1 | 8/29 = 28% / 12/166 = 7% | 16/57 = 28% / 8/138 = 6% | 6/12, 11/31 |
| R1\|R2 OR 4B a3 | 8/29 = 28% / 11/166 = 7% | 19/57 = 33% / 6/138 = 4% | 6/12, 11/31 |
| R1\|R2 AND any judge | 8/29 = 28% / 11/166 = 7% | 14/57 = 25% / 6/138 = 4% | 6/12, 10/31 |

OR cannot go below the rule's own false-"no" rate (7% on 4B turns, above the line), so the dev fit leaves the judge
very little room; it adds 2 to 5 failed turns. AND collapses to the rule (the dev fit picks the threshold 1.0). The
best combination is R1|R2 OR decider-0.8b c2 on 4B turns (34%) and R1|R2 OR the 4B a3 on 2B turns (33% at 4%).

### Italian vs English

AUROC over all 380 turns per model (17 to 69 failed turns per cell, about plus or minus 0.1): decider-2b c1 v2 4B EN
0.753, IT 0.757, 2B EN 0.781, IT 0.827 (v1 0.668 / 0.618 / 0.739 / 0.753); the 4B a3 0.594 / 0.734 / 0.703 / 0.848;
decider-0.8b c2 0.567 / 0.682 / 0.654 / 0.762. The gain is in both languages; Italian stays at or above English, and
English 4B turns stay the weakest cell for every judge but decider-2b.

### Retry loop, updated

Fixable failed turns (unchanged: 25 of 55 on the 4B, 55 of 107 on the 2B) caught on the test half at the dev
threshold: decider-2b c1 v2 3/12 and 11/31 (v1 1/12 and 4/31), the 4B a3 2/12 and 11/31 (v1 2/12 and 5/31),
decider-0.8b c2 2/12 and 8/31 (v1 2/12 and 5/31), R1|R2 OR decider-0.8b c2 7/12 and 11/31 (R1|R2 alone 6/12 and
10/31). Scaled to the 380 turns with half of the retries succeeding [E]: the best combination gains about 7 4B turns
(+1.9 points) and about 10 2B turns (+2.6 points) [E], against about 6 and 9 for R1|R2 alone in T101. The cost does
not change: at 6 to 7% false "no", about 20 right 4B turns and 16 right 2B turns per 380 get an extra step [E].

### Gate, v2

| gate | needed | best measured, v2 | verdict |
|---|---|---|---|
| failed turns caught at <= 5% false "no" | >= 50% | 17% (4B turns) and 28 to 35% (2B turns) for the judges alone; 28 to 34% for R1\|R2 OR a judge at 4 to 7% false "no" | fail |

Still no-go. The hypothesis holds in part: the final answer did fool the judges (AUROC up by about 0.1, decider-2b
reaches 0.86 on 2B turns), but at the 5% line recall stays far from 50%. What is left is what the trace cannot show:
whether the request needed a tool at all, which tool the label expects, and a slot fact copied into a value. Removing
the answer does not change that, and the verb gate shows that the request text alone does not tell an action from a
question either. Calibration is worse without the answer for some phrasings (decider-0.8b c2 ECE 0.36 on 4B turns),
so a fixed threshold would need refitting per model.

Files: `judge2.py` (GPU host, reuses `judge.py`), `analyze2.py` (reuses `analyze.py`: v1, v2, gated and combined
judges in one table), `states2.jsonl`, `scores2.json`, `res2_ok.txt`, `res2_goal.txt`.

```sh
D=docs/spikes/goaljudge
python3 $D/judge2.py $D/states.jsonl $D/states2.jsonl $D/scores2.json decider-0.8b decider-2b qwen-4b   # GPU
python3 $D/analyze2.py $D/states.jsonl $D/scores.json $D/scores2.json > $D/res2_ok.txt
python3 $D/analyze2.py $D/states.jsonl $D/scores.json $D/scores2.json --label goal_ok > $D/res2_goal.txt
```

Limits: the same test-half sizes as T101 (29 and 57 failed turns, recall about plus or minus 10 to 15 points); three
new phrasings and one new choice, no tuning beyond that; the verb gate uses the R1 list only (a better action detector
was not tried, and it would need the same information the judge lacks).
