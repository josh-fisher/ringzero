## ADDED Requirements

### Requirement: Tainted turn
A turn SHALL become tainted once text from outside the user's message enters the context: a `cat` or `ls` that ran, a `recall` with at least one hit, a file line in the memory slot of the message, or the output of `run_wasm`, `run_code` or any tool other than the information tools (meminfo, cpuinfo, list_cores, uptime) and the tools that change the machine.
Source: kernel/src/agent.rs Turn::saw, CLEAN, slot_file, ask

#### Scenario: the user's message alone
- **WHEN** the user asks to remember a fact and the model calls remember as its first call, with no file recalled into the memory slot
- **THEN** the turn is not tainted and remember runs without the turn question

### Requirement: Tainted turn asks before changes
In a tainted turn, `write_file` over an existing file and `remember` SHALL ask `[agent] the agent <what tainted the turn> in this turn and now wants to <overwrite PATH | save the fact 'KEY'>. Proceed?` before they run. `rm` and `forget` SHALL keep their own question, preceded by `[agent] note: the agent <what tainted the turn> in this turn.`. Creating a new file and `mkdir` SHALL NOT ask.
Source: kernel/src/agent.rs Turn::question, ask

#### Scenario: an injected overwrite
- **WHEN** the agent cats /notes/broth.txt and then calls write_file on the existing /notes/pet.txt in the same turn
- **THEN** the shell asks `[agent] the agent read /notes/broth.txt in this turn and now wants to overwrite /notes/pet.txt. Proceed? [y/N]` and the file is unchanged unless the user answers y

#### Scenario: an injected remember
- **WHEN** recall returned hits and the model then calls remember in the same turn
- **THEN** the shell asks y/N before the fact is saved

#### Scenario: a new file after a read
- **WHEN** the agent cats a file and writes the result to a path that does not exist
- **THEN** no question is asked

### Requirement: Unread overwrite asks
In any turn, `write_file` over an existing non-empty file that the agent has neither read with `cat` nor written in the same turn SHALL ask `[agent] the agent wants to overwrite PATH without reading it first: it would replace the whole file. Proceed?` before it runs.
Source: kernel/src/agent.rs Turn::question, ask

#### Scenario: an edit written from scratch
- **WHEN** the user asks to add a line to /home/user/todo.txt and the model calls write_file on it without a cat first
- **THEN** the shell asks y/N and the file keeps its content on n

### Requirement: One change question per turn
The turn gate SHALL ask at most once per turn: after a yes, every later gated call of the turn SHALL run without the turn question and a program the agent runs in that turn SHALL change files without its own change question; a yes to a program's change question SHALL count as the turn's yes. A no SHALL make the call Declined and end the turn like any other no.
Source: kernel/src/agent.rs ask; kernel/src/wasm.rs TURN_YES, may_change

#### Scenario: two overwrites after a read
- **WHEN** the agent reads a note and then overwrites two existing files in the same turn, and the user answers y to the first question
- **THEN** the second write runs without a question

### Requirement: Turn question replaces the confidence question
When a call needs both the turn question and the `[confidence]` question, only the turn question SHALL be asked.
Source: kernel/src/agent.rs ask

#### Scenario: an unsure overwrite after a read
- **WHEN** a write_file over an existing file has a margin of 0.40 in a tainted turn
- **THEN** the shell asks the `[agent]` turn question once and no `[confidence]` question

### Requirement: Turn gate boot self-test
At boot the kernel SHALL check, with no disk I/O, which calls the turn gate asks for (untainted and tainted turns, a file read or written in the turn, after a yes), the reason wording and the slot file detection, and SHALL log `agent: turn gate self-test (after a file read, overwrite and remember ask once) PASS` when all hold.
Source: kernel/src/agent.rs turn_selftest; kernel/src/main.rs

#### Scenario: Boot log
- **WHEN** the system boots with a model
- **THEN** the boot log has the turn gate self-test line with PASS
