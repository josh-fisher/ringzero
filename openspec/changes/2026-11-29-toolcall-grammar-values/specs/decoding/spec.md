## ADDED Requirements

### Requirement: Tool-call grammar paths
A path value of ls, cat, write_file, mkdir and rm SHALL start with `/` after its leading whitespace; the forced `/` SHALL not count as a steer (the agent has no working directory).
Source: kernel/src/gram.rs step, fix; kernel/src/agent.rs SPECS

#### Scenario: relative path
- **WHEN** the model writes `notes.txt` as the path of write_file
- **THEN** the grammar rejects the first byte and the path starts with `/`

### Requirement: Tool-call grammar setting values
When set_setting's key came before its value, the value SHALL be one that set_setting accepts for that key (shell::agent_value): temperature a decimal from 0 to 2 (`0.7`, `2`, `.5`), cores an integer from 1 to the cores online, keyboard one of the layouts. A value before its key SHALL stay free. A masked value SHALL count as a steer.
Source: kernel/src/gram.rs step, fix; kernel/src/shell.rs agent_value; kernel/src/agent.rs AGENT_KEYS

#### Scenario: setting value outside its range
- **WHEN** 8 cores are online and the model writes key `cores`, then value `16`
- **THEN** the grammar rejects the `6`, the value ends as `1`, the call is steered and set_setting does not run
