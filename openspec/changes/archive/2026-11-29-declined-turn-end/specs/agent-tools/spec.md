## MODIFIED Requirements

### Requirement: Ask again after a decline
After a declined `[confidence]` question in a turn, every later call in the same turn of a tool that changes the machine and does not ask by itself SHALL ask `[agent] you declined a call in this turn; the agent calls a tool again. Run it?` before it runs.
Source: kernel/src/agent.rs ask

#### Scenario: Retried mkdir after a no
- **WHEN** the user declined a low-confidence write_file and the model then calls mkdir in the same turn
- **THEN** the shell asks y/N before mkdir runs

## ADDED Requirements

### Requirement: A declined question ends the turn
When the human answers no to a tool's own question (rm, forget, poweroff, reboot, a write of disk to /sys/power/state) or to the ask-again question, the turn SHALL end after that tool response: the kernel prints and records the answer `Not done: you answered no, so TOOL did not run. Nothing was changed.` (TOOL is the tool name), feeds the response and this answer into the context, and the model generates nothing more in the turn.
Source: kernel/src/agent.rs ask

#### Scenario: Declined forget
- **WHEN** the model calls forget on a saved key and the user answers `n`
- **THEN** the fact is kept, the tool response is the NOT RUN text followed by `The fact is kept.`, and the answer of the turn is `Not done: you answered no, so forget did not run. Nothing was changed.`

#### Scenario: Declined low-confidence write
- **WHEN** a write_file call has a margin below the ask line and the user answers `n` to the `[confidence]` question
- **THEN** the model gets the NOT RUN response and the turn goes on

### Requirement: Python code goes to run_code
The run_wasm description SHALL say that its programs run on a file, SHALL list python3 last among them as `python3 (only a .py file)` and SHALL say that Python code without a file goes to run_code; its list of coreutils SHALL start with sort, not wc.
Source: kernel/src/agent.rs TOOLS

#### Scenario: Calculation in Python
- **WHEN** the user asks "quanto fa 2**100? usa python"
- **THEN** the boot prefix points the model to run_code, not to run_wasm with path python3
