## ADDED Requirements

### Requirement: Manifest tools read at boot
At boot, before the grammar and the system prompt are built, the kernel SHALL read every `*.tool` file in `/var/lib/ringzero/tools` in name order, at most 4096 bytes each, and load at most 8. Each loaded tool SHALL follow the built-in ones and be logged as `tools: NAME from PATH: /bin/PROGRAM.wasm, N parameters, effects E`. No directory or no manifest SHALL leave the tool list unchanged.
Source: kernel/src/tools.rs load; kernel/src/main.rs kmain

#### Scenario: A manifest is installed
- **WHEN** `/var/lib/ringzero/tools/loan.tool` declares the tool loan with four number parameters and `/bin/loan.wasm` exists
- **THEN** the boot log has `tools: loan from /var/lib/ringzero/tools/loan.tool: /bin/loan.wasm, 4 parameters, effects None` and `agent: system prompt + 19 tools (1 from manifests)`

### Requirement: Manifest format
A manifest SHALL be `key=value` lines and whole-line `#` comments with the keys name (a-z first, then a-z, 0-9 or _, at most 24 bytes), program (default: the name), description (required, at most 400 bytes), effects (none, writes or asks; default none) and param: `NAME TYPE required|optional DESCRIPTION`, TYPE number, integer, string, path or enum(a|b|c) (at most 32 distinct values without spaces or '<'); at most 4, required first.
Source: kernel/src/tools.rs parse, ident, ty, word

#### Scenario: The loan manifest
- **WHEN** a manifest has `name=loan`, `effects=none`, a description and four `param=... number ...` lines
- **THEN** the tool loan loads with four number parameters, three required

### Requirement: Bad manifests skipped
A manifest that does not parse, or whose name is a built-in tool's or an earlier manifest tool's, SHALL be skipped with the log line `tools: PATH skipped: REASON`, and the boot SHALL go on with the other manifests.
Source: kernel/src/tools.rs load, parse

#### Scenario: An unknown type
- **WHEN** a manifest declares `param=x float required`
- **THEN** the boot log has `tools: /var/lib/ringzero/tools/broken.tool skipped: line 3: type 'float': ...` and the other tools load

### Requirement: Manifest tools fit the prompt buffer
A manifest tool's JSON line SHALL be at most 2048 bytes, and all of them together SHALL fit half of the 32 KiB prefix buffer's room after the built-in prompt; a manifest past either limit SHALL be skipped with a `tools: PATH skipped: ...` line, so no schema, the template tail or the system prompt is ever cut.
Source: kernel/src/tools.rs load, parse, JSON_MAX; kernel/src/agent.rs manifest_room, build_prefix

#### Scenario: Too many long manifests
- **WHEN** the manifests' JSON lines together exceed the room
- **THEN** the boot log has `tools: PATH skipped: the tool lines would need ...` for each one past it and the prompt is complete

### Requirement: Manifest tools in the prompt and the grammar
Each loaded manifest tool SHALL be a JSON line in the system prompt's tool list, in the layout of the built-in ones: number parameters as "number", integer as "integer", the others as "string", enum values as "enum", the required ones in "required". The grammar and the call validation SHALL use the same tool table.
Source: kernel/src/tools.rs to_json, specs; kernel/src/agent.rs specs, build_prefix, validate

#### Scenario: One manifest tool in the prompt
- **WHEN** the loan manifest is installed
- **THEN** the boot prefix grows from 1917 to 2091 tokens and the loan call ends `-> valid call` in the grammar line

### Requirement: Number parameters
A number parameter SHALL take `-?digits[.digits]`: the grammar SHALL allow one '.' after a digit and SHALL end the value only after a digit, and validation SHALL refuse any other form.
Source: kernel/src/gram.rs G::step; kernel/src/agent.rs validate

#### Scenario: A decimal value
- **WHEN** the user asks for a 450,000 mortgage at 5.75% over 25 years with 300 extra each month
- **THEN** the call is `loan(amount=450000, rate_percent=5.75, years=25, extra_per_month=300)`

### Requirement: Manifest tools run in the WASI sandbox
A call of a manifest tool SHALL run exactly `/bin/PROGRAM.wasm` with the call's values as its arguments in manifest order, with the time budget, output budget and result line of run_wasm. A missing module SHALL return an error to the model and run no other program. The call's outcome (ran, refused, declined, failed) SHALL be set by the kernel code that decided it, as for the built-in tools: Ran when the program started (any exit code, any output text), Refused for arguments that cannot be passed in order, Failed for a missing module, Declined when the user answers no to an effects=asks tool.
Source: kernel/src/tools.rs exec, argv; kernel/src/agent.rs Outcome, exec; kernel/src/wasm.rs tool_argv, report

#### Scenario: The program is missing
- **WHEN** the manifest dice is installed without `/bin/dice.wasm` and the agent calls `dice(sides=6)`
- **THEN** the result is `error: the tool dice needs /bin/dice.wasm, which is not on the disk`

#### Scenario: A program prints the decline text
- **WHEN** a manifest tool's program prints `NOT RUN: the user declined this call`
- **THEN** the result is that text as printed, the outcome is Ran, and the turn goes on without a "no"

#### Scenario: Optional parameter left out
- **WHEN** the user asks for the monthly payment of a 300,000 loan at 6.5% over 30 years
- **THEN** the call is `loan(amount=300000, rate_percent=6.5, years=30)` and the result has `monthly payment: 1,896.20`

### Requirement: Positional arguments
A left-out optional parameter SHALL end the arguments; a parameter given after a left-out one SHALL return `error: NAME takes its arguments in order: ...` to the model and run nothing.
Source: kernel/src/tools.rs argv, selftest

#### Scenario: A gap in the optional parameters
- **WHEN** a tool has the parameters a (required), b and c (optional) and a call gives a and c
- **THEN** the program does not run and the model gets the error

### Requirement: Effects decide the confirmations
effects=none SHALL treat the tool as read-only (a low-confidence call runs with the notice), effects=writes like write_file (a low-confidence call asks y/N, /undo notes the call), and effects=asks like rm (every call asks y/N; no gives the declined result and runs nothing).
Source: kernel/src/agent.rs fx, asks, ask_low, exec; kernel/src/tools.rs exec

#### Scenario: A tool that asks
- **WHEN** the user asks to delete the todo note and the agent calls delete_note (effects=asks)
- **THEN** the shell asks `[agent] wants to run the tool delete_note (todo). Proceed? [y/N]` and a no keeps the file

#### Scenario: A writing tool under low confidence
- **WHEN** the kernel is built with `CONF_ASK=100` and the agent calls add_note (effects=writes)
- **THEN** the shell asks `the agent is not sure about this call. Run it?` while a loan call runs with the low-confidence notice

### Requirement: Only the user installs a tool
The manifests SHALL be read only from `/var/lib/ringzero/tools`, which the agent's write_file, mkdir and rm refuse and WASI programs can only read. A WASI rename SHALL also refuse `/`, `/var` and `/var/lib` as source or target, so a program cannot swap in a staged copy of `/var/lib/ringzero`.
Source: kernel/src/tools.rs DIR; kernel/src/agent.rs fs_tool; kernel/src/wasm.rs data_ro, data_tree, path_rename

#### Scenario: The agent tries to install a tool
- **WHEN** the user asks the agent to create `/var/lib/ringzero/tools/evil.tool`
- **THEN** write_file returns `permission denied: ringzero's own data (use remember and forget)` and `!run touch` on the same path fails with Permission denied

#### Scenario: A program renames /var
- **WHEN** the user runs `!run mv /var /x`
- **THEN** mv fails with Permission denied and /var/lib/ringzero is unchanged
