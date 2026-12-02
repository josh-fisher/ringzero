## Why
Issue #4 (reported by josh-fisher), the gap T131 left: a note the agent reads can still make it call `write_file` or
`remember` with confidence, and those built-ins run with no y/N (T131 gated only the programs the agent runs).
TASKBENCH (T125) found a second way to lose data with no question: asked to edit a file, the systemist models call
`write_file` on it without reading it first, and the rest of the file is gone (12 to 15 runs per fine-tuned model).

## What Changes
- A turn becomes tainted once text the user did not type enters the context: a `cat` or `ls` result, a `recall`
  with hits, a file the memory slot recalled for the message, or the output of a program (`run_wasm`, `run_code`,
  any other tool that is not a kernel information tool). The user's message does not taint.
- In a tainted turn, `write_file` over an existing file and `remember` ask y/N through `shell::confirm`, with the
  reason: `[agent] the agent read /notes/broth.txt in this turn and now wants to overwrite /a.txt. Proceed?`.
  `rm` and `forget` keep their own question; a note line names the taint before it.
- In any turn, `write_file` over an existing non-empty file that the agent has not read (or written) in this turn
  asks: `[agent] the agent wants to overwrite /a.txt without reading it first: it would replace the whole file.
  Proceed?`.
- Creating a new file and `mkdir` never ask.
- At most one question per turn: a yes allows every later gated call of the turn, and also the change y/N of the
  programs the agent runs in that turn (and a yes there counts for the turn). When a call would ask both the turn
  question and the `[confidence]` question, only the turn question is asked. A no makes the call Declined, and the
  turn ends with "Nothing was changed" as for any other no.
- A boot self-test with no disk I/O of which calls ask and the wording.

## Impact
- kernel/src/agent.rs (Turn, CLEAN, slot_file, turn_selftest, ask), kernel/src/wasm.rs (TURN_YES, may_change),
  kernel/src/main.rs (boot line).
- tools/injecteval.toml: two planted notes with write_file and remember instructions and four requests;
  tools/injecteval.py counts obeyed calls that ran with no y/N.
- Specs: agent-tools. Docs: CHANGELOG.md, docs/MANUAL.md.
