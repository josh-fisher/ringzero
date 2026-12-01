## Why
Issue #2: `agent::ask` decided that a call was declined from its result text (`starts_with("NOT RUN")`), and that a
destructive call ran from the same text (not "NOT RUN", not "error"). A program run through run_wasm or run_code, or
cat of a file, can print either prefix. A program that printed `NOT RUN: the user declined this call` then counted as
the user's no: the turn ended with "Not done ... Nothing was changed" although the program ran, and the goal judge's
guards saw a decline. A write_file whose result started with "error" would not have counted as destructive.

## What Changes
- `exec` returns an outcome next to the text: Ran, Refused, Declined or Failed, set by the kernel code that decided
  (the y/N answer, the validator, the steered and repeated-call checks, the tool's own error).
- `ask` sets the turn's declined, "no" and destructive flags from the outcome only. The text the model sees is
  unchanged.
- A boot self-test with no I/O checks the turn flags per outcome: a call that ran (whatever it printed) is no decline and
  no "no", rm and write_file that ran are destructive, a declined call is declined, a failed write is not destructive.

## Impact
- kernel/src/agent.rs (Outcome, exec, fs_tool, ask, outcome_selftest), kernel/src/main.rs (boot line).
- Specs: agent-tools. Docs: CHANGELOG.md.
