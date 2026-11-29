## ADDED Requirements

### Requirement: Tool-call grammar paths
A path value of ls, cat, write_file, mkdir and rm SHALL start with `/` after its leading whitespace; the forced `/` SHALL not count as a steer (the agent has no working directory).
Source: kernel/src/gram.rs step, fix; kernel/src/agent.rs SPECS

#### Scenario: relative path
- **WHEN** the model writes `notes.txt` as the path of write_file
- **THEN** the grammar rejects the first byte and the path starts with `/`

### Requirement: Tool-call grammar setting values
When set_setting's key came before its value, the value SHALL have the type set_setting parses for that key (shell::agent_value): temperature a decimal number (`0.7`, `2`, `.5`), cores digits, keyboard any word. Ranges SHALL stay with set_setting, so an out-of-range request gets its error with the limits. A value before its key SHALL stay free. A masked value SHALL count as a steer.
Source: kernel/src/gram.rs step, fix; kernel/src/shell.rs agent_value; kernel/src/agent.rs AGENT_KEYS

#### Scenario: setting value of the wrong type
- **WHEN** the model writes key `cores`, then value `off`
- **THEN** the grammar rejects `off`, the call is steered and set_setting does not run

#### Scenario: setting value out of range
- **WHEN** 8 cores are online and the model writes key `cores`, then value `16`
- **THEN** the grammar keeps `16` and set_setting answers `error: cores must be 1..8`
