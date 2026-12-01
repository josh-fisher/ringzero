## ADDED Requirements

### Requirement: Manifest tools loaded at boot
At boot, before the grammar and the system prompt are built, the kernel SHALL read every `*.tool` file in `/var/lib/ringzero/tools` (sorted, at most 8 loaded, at most 4096 bytes each). A manifest is `key=value` lines and `#` comments with the keys name (a-z first, then a-z, 0-9, _, at most 24 bytes, not the name of a built-in or an earlier manifest tool), program (default: the name), description (required, at most 400 bytes), effects (none, writes or asks; default none) and param (`NAME TYPE required|optional DESCRIPTION`, TYPE number, integer, string, path or enum(a|b|c); at most 4, required ones first). Each manifest that parses SHALL add its tool after the built-in ones, logged as `tools: NAME from PATH: /bin/PROGRAM.wasm, N parameters, effects E`; one that does not SHALL be skipped with `tools: PATH skipped: REASON`, and the boot SHALL go on.
Source: kernel/src/tools.rs load, parse, ident, ty; kernel/src/main.rs kmain

#### Scenario: A manifest is installed
- **WHEN** `/var/lib/ringzero/tools/loan.tool` declares the tool loan with four number parameters and `/bin/loan.wasm` exists
- **THEN** the boot log has `tools: loan from /var/lib/ringzero/tools/loan.tool: /bin/loan.wasm, 4 parameters, effects None` and `agent: system prompt + 19 tools (1 from manifests)`

#### Scenario: A manifest does not parse
- **WHEN** a manifest declares `param=x float required`
- **THEN** the boot log has `tools: /var/lib/ringzero/tools/broken.tool skipped: line 3: type 'float': ...` and the other tools load

### Requirement: Manifest tools in the prompt and the grammar
Each loaded manifest tool SHALL be in the system prompt's tool list as a JSON line in the layout of the built-in ones (number parameters as "number", integer as "integer", the others as "string", enum values as "enum", the required ones in "required"), and in the tool table the grammar and validation use. A number parameter SHALL take `-?digits[.digits]`: the grammar allows one '.' after a digit and a value that ends in a digit.
Source: kernel/src/tools.rs to_json, specs; kernel/src/agent.rs specs, build_prefix, validate; kernel/src/gram.rs G::step

#### Scenario: A decimal value
- **WHEN** the user asks for a mortgage at 5.75%
- **THEN** the call is `loan(amount=450000, rate_percent=5.75, years=25, extra_per_month=300)` and the grammar line ends `-> valid call`

### Requirement: Manifest tools run in the WASI sandbox
A call of a manifest tool SHALL run `/bin/PROGRAM.wasm` with the call's values as its arguments in manifest order, with the time budget, output budget and result line of run_wasm. A left-out optional parameter SHALL end the arguments; a parameter given after a left-out one SHALL return an error to the model and run nothing. Effects SHALL place the tool in the confidence rules: none like a read-only tool, writes like write_file (a low-confidence call asks y/N), asks like rm (every call asks y/N; no is the declined result).
Source: kernel/src/tools.rs exec, effects; kernel/src/wasm.rs tool_argv, report; kernel/src/agent.rs exec, fx, asks, ask_low

#### Scenario: Optional parameter left out
- **WHEN** the user asks for the monthly payment of a 300,000 loan at 6.5% over 30 years
- **THEN** the call is `loan(amount=300000, rate_percent=6.5, years=30)` and the result has `monthly payment: 1,896.20`

### Requirement: Only the user installs a tool
The manifests SHALL be read only from `/var/lib/ringzero/tools`, which the agent's write_file, mkdir and rm refuse and WASI programs can only read, so a tool or its description cannot be added or changed by the model or a program.
Source: kernel/src/tools.rs DIR; kernel/src/agent.rs fs_tool; kernel/src/wasm.rs (T55 read-only data)

#### Scenario: The agent tries to install a tool
- **WHEN** the agent calls write_file with path `/var/lib/ringzero/tools/x.tool`
- **THEN** the result is `permission denied: ringzero's own data (use remember and forget)`
