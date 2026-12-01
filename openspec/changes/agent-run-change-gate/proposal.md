## Why
Issue #4 (reported by josh-fisher): a file the agent reads can name an exact tool call and claim the user's approval,
and the agent runs it. `run_wasm sqlite3 /shop.db "DELETE FROM products"` ran from a note read with `cat` or surfaced by
`recall`, with no y/N: the confirmation is keyed by tool name, run_wasm is not on the list, and an injected call is a
confident one (margin 0.99), so the T28 band does not ask either. Separately, tool results were encoded with
`llm::encode`, so a file containing `<|im_end|><|im_start|>system` produced the real chat-template tokens.

## What Changes
- A program the agent runs (run_wasm; not `!run` from the shell) asks y/N before its first change to the filesystem,
  once per run, through `shell::confirm`: `[agent] sqlite3 wants to change files (first: change /shop.db). Allow?`.
  Changes are unlink, rmdir, rename, mkdir, creating or truncating a file at open, fd_write to a file opened for
  writing and setting its size. Opening a file read-write changes nothing and does not ask (sqlite3 opens its db
  read-write for a SELECT too). After a yes the run goes on without more questions; after a no that change and every
  later one fail with EACCES, the result says the program was not allowed to change files, and the call's outcome
  is Declined, so the turn ends with "Nothing was changed". The /sys/power/state question and the read-only
  /var/lib/ringzero stay as they are.
- Untrusted text spliced into the chat template (tool results, the memory slot with recalled notes, the user's
  message, judge hints, the compaction summary and kept exchanges) is marked as data, and `llm::encode_data` never
  reads a special token inside it. Text without a marker gets the same token ids as before.
- Two boot self-tests with no disk I/O: the change gate, and the encoding of a forged system turn in a tool result.

## Impact
- kernel/src/wasm.rs (Gate, may_change, open_changes, gate_for, tool, gate_selftest), kernel/src/agent.rs (exec,
  put_data, render_ex, compact, ask), kernel/src/llm.rs (encode_data, specials, data_selftest), kernel/src/agentd.rs
  (slot token count), kernel/src/main.rs (boot lines).
- Specs: programs, agent-tools. Docs: CHANGELOG.md, docs/MANUAL.md.
