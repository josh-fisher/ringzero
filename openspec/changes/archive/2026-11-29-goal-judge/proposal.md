## Why
T103 and T105 (docs/research/GOAL_JUDGE_FT.md) found a judge worth porting: the T103 tune of decider-0.8b catches
55 to 57% of the failed 4B q4 turns and 79% of the failed 2B q8 turns at 4 to 6% false "no", on the T102 state (the
request and the executed calls with their results, no final answer). T101 (docs/research/GOAL_JUDGE_SPIKE.md) gave the
loop design and its safeguards. T109 ports the judge and the loop, behind a switch that is off by default, and
measures them in-OS.

## What Changes
- A third model on the asm engine, like the embedder: boot/judge.asmbin (decider-0.8b, Q8_0) with its own engine
  context, loaded when the ISO has it (`make iso` ships it when the file exists).
- `!set judge on|off`, default off. On: after a final answer in a turn with tool calls, one judge pass; below the
  per-model threshold a visible `[judge] not done yet: ...` hint and at most 2 more tool rounds.
- Safeguards: no judge after a declined call, after rm, write_file, forget, poweroff or reboot ran, or when a call
  repeated; after the hint a repeated call does not run.
- /proc/judge: switch, model, threshold, counts and the last verdicts. `/judge [-v] STATE` for checks.

## Impact
- kernel/src/judge.rs (new), agent.rs (ask), shell.rs (setting, /judge, y/N record), procfs.rs, main.rs; Makefile.
- Specs: settings, shell-commands, proc, agent-tools, build-options.
