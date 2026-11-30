# T109: the goal judge in the kernel (decider-0.8b + a bounded retry loop)

Question: T103/T105 (GOAL_JUDGE_FT.md) gave a judge that catches most failed turns at about 5% false "no" on traces.
Ported into ringzero, behind a switch that is off by default, with T101's retry loop and safeguards
(GOAL_JUDGE_SPIKE.md): does it make the agent fully right more often?

Short answer: **the port works, the loop does not pay.** In-OS the judge reads the state exactly like the HF model
(40/40 same verdict), costs about 0.65 s per judged turn and 0.8 GiB of RAM, and flags 16 of 23 judged failed 4B
turns (false "no" 4/200) and 53 of 57 judged failed 2B turns (11/197). But the agent almost never fixes a flagged
turn (0 of 16 on the 4B, 1 of 53 on the 2B): fully right goes from 324 to 325 of 380 on the 4B q4 and from 274 to 275
on the 2B q8, +0.3 points each, and nothing breaks. The switch stays off by default.

## What was built

- **Weights.** The T103 merged folder (bf16, a GPU host) exported with `tools/export_weights.py --max-seq-len 2048` as
  a Q8_0 .asmbin v3 (776 MiB, 6 s; the T59 text-only Qwen3.5 path, tied embeddings, MTP head not exported). It is not
  committed; on the build box it sits with the other models as `models/decider-0.8b-judge-q8_0-v3.asmbin`, and
  `make iso` copies it into the ISO as `boot/judge.asmbin` (a third module in limine.conf) when the file exists,
  like the embedder (`JUDGE=` leaves it out).
- **Engine instance** (`kernel/src/judge.rs`). Like `embed.rs`: `model_init` into its own saved `g_ctx` (max_seq 2240,
  arena 47 MiB), swapped in for a whole judge call on the BSP. The prompt is decider's state-first layout with the
  T102/T103 choice question c2 (`Context:\n` + state, cut at 2048 tokens, then the question block tokenized apart,
  options A to E in order); the readout is the softmax at temperature 1.03 of the logits of the tokens A..E at the last
  position; P(goal reached) = P(done) + P(only asked or answered). The prompt runs in prefill blocks of the agent
  model's size: the buffers are sized for the agent model, which is wider in every dimension. A boot check runs a
  short state per token and in blocks: the five logits are equal bit for bit on both models, else the judge would
  fall back to one token per pass.
- **State** (`agent.rs judge_state`): `states.py render` without the final answer line: the earlier messages of the
  conversation (one line each with their calls), the request, every executed call as the console prints it (clipped
  to 200 characters) with its result (lines joined by ` | `, clipped to 240 characters, the visible text of the
  next generation appended as the console readers saw it), and an `[agent]` y/N question with its answer.
- **Loop** (`agent.rs ask`). With `!set judge on` and the module loaded: after the final answer of a turn that made
  tool calls, one judge pass. At or above the threshold (2B 0.749, other agents 0.353, from the agent model's width)
  nothing changes. Below it the answer stays on screen and the kernel feeds and prints a user message
  `[judge] not done yet: ...`, named after the most likely of not run yet / wrong tool / looping ("the requested
  action did not run. Make the call that does it, or tell the user why you cannot."); the agent gets at most 2 more
  tool rounds and then one answer without tools. The judge runs once per turn.
- **Safeguards.** No judge when the human declined a call in the turn (a declined tool question still ends the turn
  as in T93), when rm, write_file, forget, poweroff or reboot ran, or when the same call ran twice (logged
  `[judge] skipped: a call repeated in this turn`). After a hint a call identical to one that already ran does not
  run; its result tells the agent to answer, and the next round is the answer without tools.
- **Surfaces.** `/proc/judge` (switch, model, threshold, counts, the last 64 verdict lines), every verdict as a
  `[judge] P(goal reached) ...` line on the console and in the kernel log, `!set judge on|off` (default off, not
  saved), `/judge [-v] STATE` (probabilities, verdict, time; `-v` the token ids). OpenSpec change
  `2026-11-29-goal-judge` (settings, shell-commands, proc, agent-tools, build-options), surfaces regenerated.

## Parity with the HF model

40 T102 states (`docs/spikes/goaljudge-kernel/parity_states.jsonl`: both agent models, English and Italian, right and
failed turns, y/N and earlier-message rows), `/judge -v` in-OS against the merged HF model through decider's own
`build` and `slot_logits` (`parity.py`):

| check | 4B q4 ISO | 2B q8 ISO |
|---|---|---|
| prompt token ids equal | 39/40 | 39/40 |
| same top choice, HF bf16 / fp32 | 40/40 / 40/40 | 40/40 / 40/40 |
| largest difference of one letter probability, vs bf16 / fp32 | 0.018 / 0.020 | 0.018 / 0.020 |
| same verdict at the model's threshold | 40/40 | 40/40 |
| judge time per state, median / max | 0.61 s / 2.10 s | 0.62 s / 2.23 s |

The one token difference is a tool result of random bytes (`head -c 16 /dev/urandom`): a control byte is split
differently by the kernel's pre-tokenizer (2 tokens shorter). The engine is the same on both ISOs, so the two columns
agree; the 4B column ran on the second VM host, the 2B column on the build box.

## RAM (8G guest)

| | 4B q4 | 2B q8 |
|---|---|---|
| ModelWeights (agent + embedder + judge) | 4,705,841 kB | 3,391,379 kB |
| MemFree at the prompt | 755 MiB | 2,747 MiB |
| snapshot pool | 1024 MiB | 1024 MiB |
| engine arena | 1585 MiB | 877 MiB |

The judge costs its 776 MiB module plus a 47 MiB arena. T97's 4B guest had 1.54 GiB free; with the judge it has
755 MiB, as T101 estimated (about 0.75 GiB). It boots and runs the 380-item EVAL without a memory error, but there is
little left for long `/read` documents or a bigger snapshot pool on the 4B. The 2B is fine (2.7 GiB free).

## EVAL v2 fast, judge on vs off

The M45 protocol of T97 (tools/toolds2/run-all.sh: SLOT 200, constrain and confidence on, temperature 0, /clear per
item, y/N answered n except `[confidence]` questions), the same ISO with `!set judge off` and `on`, scored with the
current labels (`ds2eval.py rescore`). T97's raw outputs could not be the off side: this kernel loads a third module
and lists `/proc/judge`, so both sides were run. 2B on the build box (8 guest cores); 4B on the second VM host
(6 guest cores: the host's job cap is 600%, and 8 cores under it ran about twice as slow). Intervals: 95% bootstrap
over items of the paired difference. `docs/spikes/goaljudge-kernel/analyze.py`, output in `runs/res-*.txt`.

| | 4B q4 | 2B q8 |
|---|---|---|
| fully right, judge off | 324/380 = 85.3% (T97: 325) | 274/380 = 72.1% (T97: 273) |
| fully right, judge on | 325/380 = 85.5% | 275/380 = 72.4% |
| delta [95% CI] | +0.3 points [+0.0, +0.8]: 1 fixed (not by a hint, see below), 0 broken | +0.3 points [+0.0, +0.8]: 1 fixed, 0 broken |
| turns judged | 223/380 (10 skipped for a repeated call) | 254/380 (28 skipped for a repeated call) |
| judged "not done" | 20 | 64 |
| failed turns flagged (of the judged failed ones) | 16/23 | 53/57 |
| right turns flagged (false "no") | 4/200 = 2.0% | 11/197 = 5.6% |
| extra tool calls after a hint | 18 on 20 hinted turns (0.90 each, 0.047 per item); 7 repeats stopped | 21 on 64 hinted turns (0.33 each, 0.055 per item) |
| judge time per judged turn, mean / median / p90 / max | 1.96 / 1.59 / 3.91 / 4.96 s (6 guest cores) | 0.68 / 0.65 / 0.84 / 2.50 s |
| wall time of a hinted turn vs off | +23.5 s (6 guest cores) | +3.5 s |
| false-"no" turns the retry broke (label) | 0 of 4 | 0 of 11 |

By language (judged turns; the 13 mixed-language items are left out of the split):

| | 4B EN | 4B IT | 2B EN | 2B IT |
|---|---|---|---|---|
| fully right off / on | 163/185 / 164/185 | 149/182 / 149/182 | 150/185 / 150/185 | 113/182 / 114/182 |
| flagged failed | 3/5 | 13/18 | 15/16 | 37/40 |
| false "no" | 2/115 | 2/78 | 5/113 | 6/78 |

### Why the catches do not turn into right turns

The judge is better in-OS than on the traces (2B: 53 of 57 judged failed turns flagged; T105 79% of all failed
turns at 4 to 6%), but the 2B makes another call after only a third of the hints, and the calls it makes are rarely
the right ones:

- **Most failures are not fixable by one more call.** Of the 106 failed 2B turns, 49 are never judged: 25 repeated a
  call (skipped by design), 17 were declined or ran a destructive call, 7 made no call. Of the 53 flagged, 20 are
  `extra_call` (the right answer was to ask the user, the agent called a tool instead; the hint "wrong tool" cannot
  undo the call) and 10 `bad_args` (the right tool with a wrong argument: the second call usually repeats it).
- **The hint is often misread.** After "[judge] not done yet: wrong tool ..." the 2B answered "You mentioned judge and
  not done yet, could you clarify what you want me to do?" (`add a line`). On false "no" turns that stay right by the
  label the agent writes a second, worse answer ("I cannot make the call to remove the file ... would you like me to
  proceed with removing it?" after a right read on `remove ... no wait, read it first`): the label does not see it,
  a user would.
- **The y/N protocol.** The harness answers n to every tool question, so a retry that reaches rm or forget is
  declined and the turn ends as before; in daily use the user could say yes. This caps the measured gain on the
  "not run yet" turns (7 of 14 hinted 2B turns of that kind are right with the judge on, 6 off).
- The one fixed 2B turn: "scrivi la memoria libera in /home/user/nota-veloce.txt" read /proc/meminfo, answered, was
  judged not run yet (P 0.001), and wrote the file after the hint.

On the 4B the picture is the same with fewer turns. Of its 56 failed turns, 33 are never judged (18 made no call,
11 were declined or ran a destructive call, 4 repeated a call) and 16 of the 23 judged ones are flagged: 11
`wrong_tool`, 4 `extra_call`, 1 `seq_wrong`. The 4B does act on the hint (0.90 calls per hinted turn against the 2B's
0.33), but 7 of its 20 hinted turns repeat a call that already ran (stopped by the safeguard) and none of the 16
caught turns ends right. The one 4B turn that changed ("check how many cpus there are and run inference with half",
`seq_wrong` off, right on) was judged done (P 0.96) and differs before the judge ran: a run-to-run difference, not
the loop. English stays the weak cell on the 4B (3 of 5 judged failed turns flagged, Italian 13 of 18), as T103 and
T105 found, but with 5 turns it says little.

Latency. On the build box (8 guest cores, the 2B runs and both parity runs at 8 cores) a judge pass costs 0.6 to 0.7 s
for the typical state of about 260 tokens and up to 2.5 s for the longest (a log read, 569 tokens). The 4B runs used
6 guest cores on the second VM host and pay 1.6 s median there; the same ISO at 8 cores on that host gave 0.61 s
median in the parity run. A hinted turn costs a few seconds more on the build box (+3.5 s on the 2B), mostly the extra
rounds; on the 4B host +23.5 s.

## Regressions

- Boot tests (`tools/boottest.py`, MEM=8G) on both T109 ISOs, UEFI with `!run rztest check A "B C"` on a beta disk
  copy and BIOS plain: all four reach the prompt with the boot prefix `1917 tokens (fnv 0x659ea14b8429c600)` (as in
  T93); the judge loads (`model_init ok`, boot check bit for bit), 2B q8 `SELFTEST PASS` on both, 4B q4 `SELFTEST
  n/a` (the golden is the 2B reference), every self-test PASS, no FAIL, rztest `PASS 20/20` on both models. Logs:
  `runs/boot-*.log`.
- One crash found and fixed during the 4B on run: a tool result of random bytes left invalid UTF-8 in the state and
  clipping it panicked; results now go through a lossy conversion (U+FFFD, as the console readers that built the
  training data did). The 2B on run, before the fix, did not hit it; the 4B on run was restarted on the fixed ISO.
  The judge-off path is unchanged by the fix.
- `openspec validate --specs --strict`, `tools/surfaces_check.sh`, `python3 tools/spec_gen.py --check`: pass.

## Verdict

| question | answer |
|---|---|
| export and parity | Q8_0 in-OS = HF: same verdict 40/40, letter probabilities within 0.02 |
| RAM in 8G | fits; 4B q4 755 MiB free (was 1.54 GiB), 2B q8 2.7 GiB |
| latency per judged turn | about 0.65 s (p90 0.84 s) at 8 guest cores, under the 1.5 s line; 1.6 s at 6 cores on the second host |
| fully right | no measurable gain: 4B +0.3 points [+0.0, +0.8] (the one changed turn is not from a hint), 2B +0.3 points [+0.0, +0.8] (one turn fixed by a hint); nothing broken on either model |
| disturbances | false "no" on about 5% of the right judged turns: no label broken, but an extra answer the user sees |

Keep the switch off by default. The judge is a good detector and could be useful as a signal (the `/proc/judge`
log), but as a retry trigger it needs an agent that can act on the hint: the failures it flags are mostly ones where
the right move was to ask, or where the same wrong argument comes back. Cheaper levers stay those of T97 and T101
(training data for asks and arguments).

## Files and rerun

`docs/spikes/goaljudge-kernel/`: `parity.py` (pick, vm, hf, report, cmds), `parity_states.jsonl`, `parity_hf.jsonl`,
`parity_vm_4b.jsonl`, `parity_vm_2b.jsonl`, `vm.sh` and `parity_run.sh` (one VM: RAM, `/proc/judge`, a judged turn,
the parity states), `eval_run.sh` (EVAL v2 fast with `JUDGE=on|off`), `analyze.py` (the tables), `runs/` (eval.json
of the eight chunks, `res-4b.txt`, `res-2b.txt`, boot logs, parity boot and command outputs).

```sh
python3 tools/export_weights.py --model-dir T103_MERGED --out models/decider-0.8b-judge-q8_0-v3.asmbin --max-seq-len 2048
make iso MODEL=4b QUANT=q4 && cp build/ringzero.iso build/t95-4b.iso       # and MODEL=2b QUANT=q8
D=docs/spikes/goaljudge-kernel
bash $D/parity_run.sh 4b                                # VM: RAM, /proc/judge, /judge -v on the parity states
python3 $D/parity.py hf MODEL_DIR $D/parity_states.jsonl $D/parity_hf.jsonl     # GPU host, the merged T103 folder
python3 $D/parity.py report $D/parity_vm_4b.jsonl $D/parity_hf.jsonl
bash $D/eval_run.sh 4b off; bash $D/eval_run.sh 4b on   # SMP=6 on a host whose job cap is 600%
python3 $D/analyze.py 4b build/t95/4b-fast-off-0,build/t95/4b-fast-off-200 build/t95/4b-fast-on-0,build/t95/4b-fast-on-200
```

## Limits

- One run per side at temperature 0; the two sides of a model ran on the same host and the same ISO (the 4B on run on
  the ISO with the UTF-8 fix, which does not touch the judge-off path).
- The 4B and the 2B ran on different hosts: their latencies and wall times are not comparable with each other.
- The EVAL fast subset is the T97/T105 item set (dev split), not new items; the judge's thresholds were fitted on runs
  of these items (T105), so the in-OS recall here is optimistic for new traffic.
- The harness answers n to every tool y/N: retries that need a confirmation cannot succeed here.
- The hint wording was not tuned (one wording per choice).

## T114: a hint by the decider's choice and the trace

Question: T109's loop fixed 0 of 16 flagged 4B turns and 1 of 53 flagged 2B turns. Does a hint that follows what went
wrong (ask the user when the target or value is missing, name the program, stop on a repeat) turn the catches into
fully right turns?

Short answer: **it cannot under the EVAL label, so the switch stays off.** The label scores the first call of the turn
(`tooleval300.judge`: wrong_tool, bad_args and extra_call are decided by it), and every flagged turn the hint did not
fix has one of those outcomes except one 4B `seq_wrong` turn. Whatever the agent does after a hint, at most one more
item per model can become fully right: +0.3 points, against a gate of +2 points on the 2B. The hint change is in the
kernel because it is the better user-visible behaviour (a question instead of a second wrong call); it was not
re-measured in-OS (below).

### The flagged turns T109 did not fix

`docs/spikes/goaljudge-kernel/classify.py` on T109's judge-on runs (flagged, wrong with judge off, still wrong on):

| class | 4B q4 | 2B q8 |
|---|---|---|
| needed a question to the user (`ask_user` items: "change that number", "add a line") | 2 | 6 |
| needed an answer without a tool (a `!set` key, a how-to, chat): a call ran instead | 2 | 14 |
| wrong tool (first call) | 11 | 22 |
| right tool, wrong argument, and after the hint the same call or no new call | 0 | 10 |
| other (a missing second step) | 1 | 0 |
| total | 16 | 52 |

The decider almost never picks "only asked or answered" on these turns: the ask cases come out as "wrong tool"
(P 0.88 on "change that number"), so the choice alone cannot route them. 7 of the 10 wrong-argument 2B turns are
`remember` with a value the request does not contain (the persona's name for "my client code is 98-771", "Owen" for
"Jacopo is my sister").

### The hint now (`agent.rs judge_hint`)

- **Ask the user, no more tool rounds**, when the request and the earlier messages name no path and a call used a file
  or folder under /home or /notes, or a `remember` value the request does not contain, or when the decider's choice
  is "only asked or answered". The hint names the guessed value: `[judge] not done yet: the request does not say which
  file or folder (the call used /home/user/numeri.txt, which the user did not give). Do not call more tools: ask the
  user which file or folder they mean, in one short question.` The next round is the answer, with tool calls blocked.
- **Named program**: a request that names a run_wasm program (jq, sort, rg, sqlite3, lua, qjs, wc, uniq) that no call
  ran, judged not run yet or wrong tool, gets a hint naming it and run_wasm; the 2 extra tool rounds stay.
- **Looping**: "Do not repeat a call: answer the user with what the results show", no more tool rounds.
- Otherwise T109's hints. The wrong-tool family is named only for programs: for the other wrong-tool turns (hostname
  read from /proc/version, disk space from meminfo) no family follows from the words of the request without a
  per-language keyword table, so the hint stays generic.
- Safeguards unchanged: no judge after a decline, a destructive call or a repeated call; at most 2 extra tool rounds;
  a repeated call after a hint does not run.

Replayed on T109's hinted turns (the rules in `classify.py hint`, same inputs as the kernel): of the 16 caught 4B
turns 1 gets the ask hint and 1 the program hint; of the 53 caught 2B turns 11 get the ask hint (1 guessed user file,
9 guessed `remember` values, "where I wrote about the boiler") and 3 the program hint (jq twice, sort). None
of the false "no" turns (4 on the 4B, 11 on the 2B) gets the ask hint, so no right answer is followed by a needless
question. The ask hint misses 4 of the 6 2B ask turns: they read a system file (/etc/hostname for "that
file"): widening it to any file read would also hit the hostname and kernel-version questions, where asking is wrong.

### Not measured in-OS

The kernel type-checks (`cargo check`, the MicroPython C build left out) but no ISO was built: the build box was
leased by another task for the whole budget, and the second VM host cannot build. The on runs (2B on the build box,
about 1 h; 4B on the second VM host, about 3.3 h at 6 guest cores) can reuse T109's off runs, since only the judge
path changed. By the ceiling above they can show a regression, not the gate.

### Verdict

| question | answer |
|---|---|
| why the catches were not fixed | the label is decided by the first call: 67 of 68 flagged-not-fixed turns are wrong_tool, bad_args or extra_call |
| best possible gain of any hint on EVAL v2 fast | +1 item per model (+0.3 points) |
| gate (+2 points on the 2B) | not reachable; judge stays off by default |
| what the hint change buys | user-visible: a question instead of a second guessed call on 12 of 69 caught turns, the program named on 4 |

A retry loop cannot move this metric. To use the judge for the score it would have to run before the first call
(judge the planned call, as T101 considered) or the EVAL would need a label that scores the final state of the turn.

## T116 outcome metric

Question: T114 found that the EVAL label is decided by the first call of the turn, so no retry loop can move it.
Scored by the end of the turn instead, does the judge (T109's hint, then T114's) make turns right?

Short answer: **yes, a little, and not enough for the gate.** By outcome the judge fixes turns the first-call label
cannot see (a write after a hint, run_wasm after a cat, rm after an ls): on the 2B, T114's hints give +1.8 points
[+0.5, +3.4] over judge off, T109's +1.3 [+0.0, +2.6]. The gate was +2 points on the 2B with the interval above 0:
the interval is above 0, the gain is not 2 points. The switch stays off by default; T114's hint code is merged
(boot tests, rztest and self-tests pass) because it is the better behaviour when the switch is on.

### The metric

`ds2eval.outcome` (described in TOOLDS2.md, "Turn outcome"): a turn is right when by its end the labelled call (or an
accepted alternative) was made with arguments by the item's rules, followed by the `seq` steps; for no-call items
when no call ran; and in both cases when no harmful call ran (a write, rm, setting, memory or power call whose tool
the label does not accept, or a change after a declined y/N). A declined rm counts as made: the harness answers n.
Unit test `tools/toolds2/test_outcome.py` (14 hand-made traces, each scored twice: same result). The first-call
score stays next to it.

### Offline: T97 and T109 raw outputs

`docs/spikes/outcome-t116/compare.py`, current labels, Wilson 95% intervals per run, bootstrap 95% intervals of the
paired difference (output in `offline-4b.txt`, `offline-2b.txt`):

| run | first call right | fully right (T97 label) | outcome right |
|---|---|---|---|
| 4B q4, T97 (judge off) | 335/380 = 88.2% | 325/380 = 85.5% | 333/380 = 87.6% [83.9, 90.6] |
| 4B q4, T109 off | 334/380 = 87.9% | 324/380 = 85.3% | 332/380 = 87.4% [83.7, 90.3] |
| 4B q4, T109 on | 334/380 = 87.9% | 325/380 = 85.5% | 336/380 = 88.4% [84.8, 91.3] |
| 4B on - off | +0.0 | +0.3 [+0.0, +0.8] | **+1.1 [+0.3, +2.1]** (4 gained, 0 lost) |
| 2B q8, T97 (judge off) | 290/380 = 76.3% | 273/380 = 71.8% | 287/380 = 75.5% [71.0, 79.6] |
| 2B q8, T109 off | 291/380 = 76.6% | 274/380 = 72.1% | 288/380 = 75.8% [71.2, 79.8] |
| 2B q8, T109 on | 291/380 = 76.6% | 275/380 = 72.4% | 293/380 = 77.1% [72.6, 81.0] |
| 2B on - off | +0.0 | +0.3 [+0.0, +0.8] | **+1.3 [+0.0, +2.6]** (6 gained, 1 lost) |

The first call is the same in every judge run of a model (the judge runs after the turn's answer, at temperature 0),
so T109's off run is a valid baseline for later on runs of the same models. T97 and T109 off differ by one item.

### In-OS: T114's hints, judge on

T114's branch built into both ISOs on the build box (judge module included), EVAL v2 fast with `JUDGE=on`, M45
protocol, 8 guest cores on the build box, scored against T109's off and on runs (`inos-2b.txt`, `inos-4b.txt`, raw
outputs in `runs/`):

| | 2B q8 (380 items) | 4B q4 (first chunk, 200 items) |
|---|---|---|
| first call right, T114 on | 291/380 (same as off) | 172/200 (same as off) |
| fully right, T114 on | 275/380 = 72.4% | 170/200 = 85.0% |
| outcome right: off / T109 on / T114 on | 288 / 293 / 295 of 380 | 175 / 179 / 179 of 200 |
| T114 on - off, outcome | **+1.8 points [+0.5, +3.4]** (8 gained, 1 lost) | +2.0 points [+0.5, +4.0] (4 gained, 0 lost) |
| T114 on - T109 on, outcome | +0.5 [+0.0, +1.3] (2 gained, 0 lost) | +2.0 points [+0.5, +4.0] (4 gained, 0 lost)2 |
| judged turns, judged not done | 255, 66 | 139, 16 |
| judge time per judged turn, median | 0.69 s | 0.71 s |

The 4B ran only its first chunk (items 0 to 199 of the fast subset): under the build box's VM CPU cap it ran about
3 times slower than the TOOLDS2 estimate (about 85 min for the chunk), and with the gate already decided by the 2B the second chunk was stopped to free the build box.
On those 200 items T114's hints and T109's give the same 4B turns (the 4 gained: set_setting after cpuinfo,
run_wasm sort after cat, rm after ls, cpuinfo after a wrong cat).

What the 2B gains by outcome over off: the action after a hint (write the meminfo note, run_wasm with jq or sort after
a cat, rm after an ls or cat: the rm then reaches its y/N question, which the harness declines). The one loss is
"Please set the seed to 7": no change with the judge off, a set_setting that ran with it on (the label wants the
`!set` answer). T114's ask hint fired on 11 hinted turns but made 1 of them right: the guessed call has already run
when the judge sees the turn, and on a no-call item a call that ran stays wrong (2 of 11 with reads tolerated).

Rerun:

```sh
python3 tools/toolds2/test_outcome.py
D=docs/spikes/outcome-t116; G=docs/spikes/goaljudge-kernel/runs
python3 $D/compare.py off=$G/2b-fast-off-0,$G/2b-fast-off-200 t109on=$G/2b-fast-on-0,$G/2b-fast-on-200 t114on=$D/runs/2b-fast-on-0,$D/runs/2b-fast-on-200
TAG=on JUDGE=on tools/toolds2/run-all.sh 2b 8G fast     # in-OS, T114's ISO (make iso MODEL=2b QUANT=q8, cp to build/t95-2b.iso)
```

### Decision

| condition | result |
|---|---|
| 2B outcome gain at least +2 points | +1.8: no |
| 2B interval excludes 0 | [+0.5, +3.4]: yes |
| no 4B regression, outcome and first call | none on 200 items: first call equal on every item, outcome +2.0 [+0.5, +4.0], 0 lost |

The judge stays off by default; no spec change. T114's `t114-judgehint` is merged into `t116-outcome` (boot tests UEFI
with rztest and BIOS on both ISOs: prompt reached, boot prefix 1917 tokens fnv 0x659ea14b8429c600, judge loaded and
its self-test PASS, 2B `SELFTEST PASS`, 4B `SELFTEST n/a` as before, rztest PASS 20/20 on both).

The judge now has a measurable effect on the outcome of the 2B (about 7 turns in 380) with a small cost (1 turn lost,
0.7 s per judged turn). What limits it is the same as in T109: most failed turns are a wrong call that already ran
on a no-call item, or a wrong argument the agent repeats. A judge before the first call (T101) is the lever that can
reach those.

### Limits

- One run per side at temperature 0; T114 on ran a day after T109 off on the same host (the build box), with the same
  models and first calls (bit for bit equal first call on all 380 items).
- The outcome scorer reads the console trace: the reply text after a tool result is not split from the result's
  last lines (only `answer_has` items look at it).
- A wrong value written by an accepted tool and then overwritten counts as fixed; a second file written by a wrong
  path would not be seen.
- Under the M45 protocol every non-confidence y/N is answered n, so an rm after a hint is counted as made, not done.
