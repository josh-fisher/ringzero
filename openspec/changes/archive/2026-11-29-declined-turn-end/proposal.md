## Why
T92 (docs/research/TOOLCALL_FIX1_RESULT.md) left two 2B q8 regressions: "use python" calculations went to
`run_wasm python3` (code_python held-out 7/8 -> 3/8), and false claims after a declined y/N rose from 4 to 7.

After a declined y/N the model already gets `NOT RUN: the user declined this call. Nothing was changed. ...`, yet
the 2B q8 still answered "Ho dimenticato il nome del tuo cane." or "Fatto. Ho cancellato il fatto ..." right after
it (T92: 7 flagged y/N cases on 382 prompts, 4 in T82), and once called poweroff again until the round limit. A
better wording cannot make this impossible; ending the turn in the kernel can.

## What Changes
- A no to a tool's own question (rm, forget, poweroff, reboot, hibernate through /sys/power/state) or to the
  ask-again question ends the turn: the kernel prints and records `Not done: you answered no, so TOOL did not run.
  Nothing was changed.` as the answer. The tool response and that answer are fed into the context, so the next
  turn sees what happened. The model writes nothing after the no.
- A no to a `[confidence]` question is unchanged: the model gets the NOT RUN response and may call another tool.
- The kernel answer is English, like the y/N questions themselves.
- run_wasm description (T92 made the 2B call `run_wasm python3` with "17 * 23" as the arguments, and copy `wc`,
  the first program of the list): programs run on a file, the coreutils list starts with sort, python3 comes last as
  "only a .py file", and "Python code without a file goes to run_code". Boot prefix 1901 -> 1917 tokens.

## Impact
- kernel/src/agent.rs turn loop (ask), TOOLS (run_wasm).
- Specs: agent-tools (Ask again after a decline modified; A declined question ends the turn, Python code goes to
  run_code added).
