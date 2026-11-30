## ADDED Requirements

### Requirement: Bytes that are not UTF-8 read as ?
The system SHALL turn every byte that is not part of a valid UTF-8 character, in a program's output and in the model's tokens, into `?` in the tool result, in the tool call the console prints and in the text fed to the context, SHALL keep a UTF-8 character split across two tokens as one character, and SHALL print such text without a fault; the boot self test of the parser SHALL check this case.
Source: kernel/src/log.rs SBuf push, as_str; kernel/src/agent.rs selftest, binary_ok

#### Scenario: Binary output
- **WHEN** the agent runs `head -16 /dev/urandom` through run_wasm
- **THEN** the tool result shows `?` for each invalid byte and the turn goes on without a fault

#### Scenario: Character split over two tokens
- **WHEN** the model writes the two bytes of `ÿ` in two tokens inside a tool call
- **THEN** the argument holds `ÿ`, not two `?`
