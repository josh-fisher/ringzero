## Why
T113 (docs/research/CRASH_CENSUS.md): `head -16 /dev/urandom` printed bytes that are not UTF-8, the model copied
them into a write_file call, and printing that call ran the console's character loop past the end of the text into
a page fault. The fix shipped with the merge, but no spec says what the user sees for such bytes.

## What Changes
- Bytes that are not UTF-8 in a program's output or in the model's tokens read as `?` in the tool result, in the
  tool call the console prints and in the context; a UTF-8 character split across two tokens stays one character.
- Printing such text never faults the console.
- The boot self test of the parser checks this case.

## Impact
- kernel/src/log.rs SBuf push, as_str; kernel/src/agent.rs selftest, binary_ok.
- Specs: agent-tools (Bytes that are not UTF-8 read as ? added).
