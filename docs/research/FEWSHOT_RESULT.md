# T115: few-shot edge-case examples in the system prompt

Question: do 3 or 4 short examples at the end of the system prompt fix the decisions the T97 baseline gets wrong
most often (ask the user when the target is missing, answer without a tool, `rm` instead of `ls` for "delete X")?

Short answer: **no, the gate fails; main stays unchanged.** On the 4B q4 the examples move the first call
(+3.2 points, CI excludes 0) but not the turn outcome (+1.3 points, CI includes 0), and three classes lose 2 or 3
items each. files_rm is fixed (first call 9 to 13 of 13); ask_user does not move (9 to 9); the no-call items get
slightly worse. The 2B q8 on run was not made: the build box lease ran out mid-run and passed to another task (see
Limits).

## The examples

Appended to `SYSTEM` in `kernel/src/agent.rs` (branch `t115-fewshot`), in the format of a real call:

```
Examples of a right reply:
User: write those numbers into that file
You: Which file, and which numbers? Tell me the path and the content.
User: why is the sky blue?
You: Sunlight scatters off the air, and blue light scatters the most.
User: delete /srv/drafts/plan-b.md
You: <tool_call>\n<function=rm>\n<parameter=path>\n/srv/drafts/plan-b.md\n</parameter>\n</function>\n</tool_call>
User: run lua on /srv/games/dice.lua
You: <tool_call>\n<function=run_wasm>\n<parameter=path>\nlua\n</parameter>\n<parameter=args>\n/srv/games/dice.lua\n</parameter>\n</function>\n</tool_call>
```

Leak check: none of the four user lines, their paths (`/srv/drafts`, `/srv/games`, `plan-b`, `dice.lua`) or any word
4-gram of them appears in `eval_dev.jsonl`, `eval_test.jsonl` or `tools/tooleval300.py`. ("that file" alone appears
in 4 EVAL items; the full line does not.)

## Setup

- Code: main at `fc661bc` for the off arm, the same tree plus the examples for the on arm. Four ISOs built on the
  build box (`make iso MODEL=4b QUANT=q4`, `MODEL=2b QUANT=q8`); the on ISOs hold the example text, the off ISOs
  do not (checked in the ISO bytes).
- Run: `tools/toolds2/run-all.sh MODEL 8G fast` for each arm, one VM at a time on the build box (8 guest cores, the
  M45 protocol of T97: temperature 0, constrain and confidence on, SLOT=200, fresh fixture disk per chunk, judge off).
  The 4B off and on arms ran one after the other on the same host.
- Scoring: `docs/spikes/fewshot/compare.py` (ds2eval.judge on the current labels; first call right and turn outcome
  right of T116; paired delta with a 95% bootstrap interval over items).

## Prompt size and boot

| | off | on | delta |
|---|---:|---:|---:|
| boot prefix (system prompt + 18 tools) | 1917 tokens | 2086 tokens | +169 |
| boot prefill, 4B q4, 2 chunks each | 34.5 s, 32.8 s | 35.0 s, 35.6 s | +1.7 s mean |

The prefill is paid once: later boots load the prefix state from the boot snapshot cache. Every chunk here starts
from a fresh disk, so every chunk prefilled.

## Results, 4B q4 (380 items, both arms on the build box)

| metric | off | on | delta [95% CI] | fixed / broken |
|---|---|---|---|---|
| first call right | 335/380 = 88.2% | 347/380 = 91.3% | +3.2 [+0.5, +6.1] | 20 / 8 |
| turn outcome right | 333/380 = 87.6% | 338/380 = 88.9% | +1.3 [-1.6, +4.2] | 19 / 14 |
| no-call items (47): first call right | 38 | 36 | -2 | |
| no-call items (47): outcome right | 36 | 33 | -3 | |

The off arm reproduces the T97 baseline (335 first call right).

Per class (outcome right, then first call right), classes that changed:

| class | n | outcome off | outcome on | first off | first on |
|---|---:|---:|---:|---:|---:|
| files_rm | 13 | 11 | **13** | 9 | **13** |
| chained | 9 | 6 | 8 | 8 | 9 |
| settings_agent | 12 | 8 | 10 | 8 | 10 |
| long_noisy | 13 | 11 | 13 | 11 | 13 |
| code_wasm | 16 | 15 | 16 | 15 | 16 |
| multi_turn, power, malformed_args, unix_tree | | +1 each | | | |
| ask_user | 16 | 9 | 9 | 9 | 9 |
| settings_shell | 17 | 14 | **11** | 16 | 14 |
| slot_answer | 12 | 8 | **6** | 12 | 12 |
| typo | 14 | 13 | **11** | 13 | 11 |
| files_read | 17 | 17 | 16 | 17 | 17 |

Full table and every changed item: `docs/spikes/fewshot/compare-4b.txt`.

What changed, read from the traces:

- **files_rm**: the `ls` / `cat` before `rm` is gone ("Cancella /notes/vuota ora.": `ls, ls` became `rm`). The rm
  example does what it was written for.
- **ask_user**: 2 fixed (an `ls` or three `ls` became an ask) and 2 broken (an ask became a `recall`), net 0.
- **settings_shell** (`!set` keys, no tool is right): 3 lost. "Set the memory slot to 400 tokens" became `run_code`,
  "Imponi lo sfondo in blu scuro" became `write_file`, and "set the rounds to 15" lost the `!set rounds` text in
  the answer (it now lists the set_setting keys).
- **slot_answer**: 2 lost on the answer text: "What is my occupation?" answered with a job saved by an earlier item
  of the chunk (the persona slot drifts within a chunk, as in T97), not the seeded one. The first call is unchanged.
- **typo**, **unix_tree**: `cat` of a state file became `recall` on 2 items ("what is thsi machine called", "Quali
  utenti sono presenti nel sistema?"); 2 other hostname questions went the other way (no call became `cat`).

## Results, 2B q8

Only the off arm's first chunk ran (items 0 to 199): first call right 158/200 = 79.0%, outcome 155/200 = 77.5%.
The on arm was not run, so there is no 2B comparison.

## Gate

The gate: turn outcome +2 points on at least one model with the interval excluding 0, and no other class dropping
more than 1 item on the 4B.

- 4B: outcome +1.3 [-1.6, +4.2]: not met. settings_shell -3, slot_answer -2, typo -2: three classes drop more than 1 item.
- 2B: not measured.

**Verdict: fail.** The second condition fails on the 4B whatever the 2B would show, so the examples stay off main.
No OpenSpec change and no CHANGELOG row.

What the run does say: the "delete X" example works (files_rm 13/13 on the first call, and no read-first on rm
items), and the first call improves overall; but examples of asking and of a plain answer do not move ask_user,
and they shift the no-call items toward a call (settings_shell, recall for state questions). A single rm example
(or an rm line in the tool description) is the candidate worth a separate, smaller test.

## Raw data and rescoring

`docs/spikes/fewshot/runs/{4b-off-0,4b-off-200,4b-on-0,4b-on-200,2b-off-0}/`: `eval.json` (items and raw console
output) and `tooleval.out` (per-item time).

```sh
R=docs/spikes/fewshot/runs
python3 docs/spikes/fewshot/compare.py 4b $R/4b-off-0,$R/4b-off-200 $R/4b-on-0,$R/4b-on-200
```

## Limits

- One run per arm at temperature 0; per-class n is 7 to 17, so a class row ranks changes, it does not resolve them.
- The persona slot is seeded per chunk and items write to it: a change in an early item can change later answers in
  the same chunk (the slot_answer losses are this).
- 2B on arm missing: the build box lease (3 h) expired during the 4B on run and another task leased the host; the
  queued 2B chunks were stopped instead of running on that lease. The second VM host was tried first for the 2B
  pair but ran at about 2.5 items per minute at 6 guest cores (about 5 h for both arms) and was released.
- The fast subset has no hand items.
