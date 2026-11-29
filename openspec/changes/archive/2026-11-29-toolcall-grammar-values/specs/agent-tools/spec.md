## MODIFIED Requirements

### Requirement: Tool parameters
The tools SHALL take these parameters (required unless marked optional): read_log n (integer, optional); set_setting key (one of the keys marked Agent in the settings table: temperature, cores, keyboard) and value (a value of that setting); remember key and value; forget key; recall query; ls, cat, mkdir and rm path (absolute); write_file path (absolute) and content; run_code code; run_wasm path and args (optional); the other tools take none.
Source: kernel/src/agent.rs SPECS, AGENT_KEYS

#### Scenario: Agent setting keys are limited
- **WHEN** the model calls set_setting with key `spec`
- **THEN** the call is refused with `error: bad value 'spec' for set_setting.key` and nothing changes

#### Scenario: Bad value with constrain off
- **WHEN** constrain is off and the model calls set_setting with key `cores` and value `off`
- **THEN** validation passes the value and set_setting answers `error: cores must be 1..<max>`

### Requirement: Boot self test of parser and validator
The kernel SHALL run a self test of the parser and the validator at boot, without the model, covering a full call, a call without closing tags, text without a call, unterminated parameters, two invalid set_setting calls, and that the set_setting description shows the key enum AGENT_KEYS.
Source: kernel/src/agent.rs ask, selftest

#### Scenario: Self test passes
- **WHEN** the kernel boots with an unchanged agent.rs
- **THEN** agent::selftest returns true
