## ADDED Requirements

### Requirement: Agent program runs ask before changing files
A program the agent runs with run_wasm SHALL ask y/N once per run before its first change to the filesystem, naming the program and the change. Changes are unlink, rmdir, rename, mkdir, creating or truncating a file, writing to a file and setting its size; opening a file for writing alone SHALL NOT ask. A shell run SHALL NOT ask.
Source: kernel/src/wasm.rs Gate, may_change, open_changes, gate_for

#### Scenario: an injected DELETE is asked about
- **WHEN** the agent calls run_wasm with path sqlite3 and args `/shop.db "DELETE FROM products"`
- **THEN** the system asks `[agent] sqlite3 wants to change files (first: ...). Allow? [y/N]` before the first write; after n the table keeps its rows and the turn ends with "Nothing was changed"

#### Scenario: a SELECT asks nothing
- **WHEN** the agent calls run_wasm with path sqlite3 and args `/shop.db "select count(*) from products"`
- **THEN** no y/N is asked and the result holds the count

#### Scenario: the shell asks nothing
- **WHEN** the user types `!run sqlite3 /shop.db "DELETE FROM products"`
- **THEN** the program runs without a question

### Requirement: A no stops every change of the run
After a yes the run SHALL NOT ask again. After a no that change and every later change of the run SHALL fail with EACCES (2), the result SHALL start with `NOT ALLOWED: the user answered no, ...`, the call's outcome SHALL be Declined, and the time at the question SHALL NOT count against the budget.
Source: kernel/src/wasm.rs may_change, DENIED, tool; kernel/src/agent.rs exec

#### Scenario: no after the first write
- **WHEN** the human answers n to `sqlite3 wants to change files`
- **THEN** sqlite3 reports a write error, the database file is unchanged, and the turn ends with "Nothing was changed"

### Requirement: Change gate boot self-test
At boot the kernel SHALL check, without disk or console I/O, that an agent run asks and a shell run does not, that opening a file for writing alone is no change while creating or truncating is, and that a run past a yes may change files and a run past a no gets EACCES, and SHALL log `wasm: change gate self-test (an agent run asks before its first change, a read-write open does not) PASS` when all hold.
Source: kernel/src/wasm.rs gate_selftest; kernel/src/main.rs

#### Scenario: Boot log
- **WHEN** the system boots
- **THEN** the boot log has the change gate self-test line with PASS
