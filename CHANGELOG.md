# Changelog

Release notes for each published version live in `release/NOTES.md` and on the GitHub releases page. This file
collects what is on `main` and not yet released, so the next release notes can be written from it.

## Unreleased (since 0.1.1)

| Change | What it brings | Measured gain |
|---|---|---|
| Fault dump and halt (T112) | a CPU exception or kernel panic stops every CPU and prints one dump (registers, symbolized backtrace, the active agent turn / agentd job / program run, the last 40 log lines) on the serial line and the screen; after a warm reset the next boot saves it to `/var/lib/ringzero/crash/last.txt`; guard pages under the boot, run and AP stacks turn a stack overflow into an immediate, labelled fault; the boot stack is 128 KiB (was 64) | diagnosis from one log instead of a one-line exception; all 8 test faults dump, halt and are saved (docs/research/FAULT_DUMP.md) |
| End-of-turn goal judge, off by default (T109) | `!set judge on`: after a turn with tool calls the tuned decider-0.8b (a third model next to the embedder, `boot/judge.asmbin`, shipped when the file exists) judges whether the request was carried out; on "not done" a visible hint and at most 2 more tool rounds, never after a decline, a destructive call or a repeated call; verdicts in `/proc/judge`, `/judge [-v] STATE` | EVAL v2 fast, judge on vs off: fully right +0.3 points on both the 4B q4 (324 to 325 of 380) and the 2B q8 (274 to 275), nothing broken (docs/research/GOAL_JUDGE_KERNEL.md); about 0.65 s per judged turn; 0.8 GiB of RAM when shipped |
| Binary tool output no longer stops the kernel (T113) | a program that prints bytes that are not UTF-8, or a model that copies them into a call, no longer faults the console; such bytes read as `?` in the tool result and the call | the T99 crash item path passes a boot self-test; BIOS and UEFI boots, rztest 20/20 and the 2B golden self-test pass |
| Tool-call routing in the system prompt (T92) | the prompt names the files that hold system state (`/proc`, `/sys`, `/etc`), the agent asks when the target or value is missing, `!set` keys the agent cannot change get the command instead of a wrong `set_setting`, `recall` is for memory only | 4B q4 first tool call right on held-out: 84.4% to 89.8% |
| Declined confirmations end the turn (T93) | after a "no" to a confirmation the kernel answers "Not done ... Nothing was changed." and the model writes nothing after it; Python code goes to `run_code`, not `run_wasm` | false "done" claims after a no: 4-7 to 0 of 382; 2B Python prompts 3/8 to 8/8; 4B held-out 90.3%, 2B 71.0% to 73.1% |
| run_wasm arguments (T94) | the run_wasm description no longer says "from /bin" and names `lua` as an example program, so "run /demo/hello.lua" calls `lua` again instead of path `/bin` | 4B q4 exact arguments on the tune split: 91/93 to 93/94, first call 177/196 kept; 2B q8 140 to 138/196 (inside run-to-run noise) |
| Exact tool-call rules in the grammar (T98) | inside a tool call a `set_setting` value must have its setting's type (temperature a number, cores digits) and a disk path must start with `/`; the agent's settable keys come from the settings spec; out-of-range values still reach `set_setting`, which names the limits | neutral, as intended: EVAL v2 fast 4B 88.2% = main, 2B 76.3% to 76.6%; a relative path now works in one call; prompt unchanged (1917 tokens) |
| Memory ranking in the kernel (T72) | dated index entries, a newer record supersedes the older one, hub and owner penalties, manual sections ranked apart, CSV/TSV split by row, no-answer floor on the raw cosine, dates readable in `/var/lib/ringzero/mem/index.tsv` | recall top-1 on the 259-query set, held-out: 44.7% to 67.5% |
| Surfaces generated from the specs (T56) | the INFO command and `!set` tables and the `/help` text are written from `openspec/specs` by `tools/spec_gen.py`; drift fails the checks | no user-visible change (`/help` byte-identical) |
| Wiki and release tooling | GitHub wiki generated from the specs (`tools/publish_wiki.sh`), releases marked latest, checksums without the raw disk | none |

Cost: the system prompt grew from 1652 to 1917 tokens (about 4 s more on the 4B's first boot, cached after).
Evaluation: `tools/tooleval300.py` (382 tool-call prompts) and `tools/memeval.py` (259 recall queries), described in
`docs/research/TOOLEVAL_300.md` and `docs/research/MEMORY_EVAL.md`.
