## ADDED Requirements

### Requirement: Declines come from the kernel, not the result text
Whether a call was declined, ends the turn as a "no", or counts as a call of rm, write_file, forget, poweroff or reboot that ran SHALL be decided from the outcome the kernel sets when it runs, refuses or asks about the call (ran, refused, declined, failed), never from the text of the tool response. A call that ran SHALL count as ran whatever its output starts with.
Source: kernel/src/agent.rs Outcome, flags, exec, fs_tool, ask

#### Scenario: A program prints the decline text
- **WHEN** the model calls run_wasm with `cat /a.txt` and /a.txt starts with `NOT RUN: the user declined this call`
- **THEN** the tool response is the file's text, the turn goes on, and the call is not counted as declined

#### Scenario: A write whose content starts with error
- **WHEN** the model calls write_file and it writes the file
- **THEN** the turn counts a destructive call, whatever the content starts with

### Requirement: Tool outcome boot self-test
At boot the kernel SHALL check, without disk or program I/O, that a call that ran counts as no decline and no "no" whatever its output, that it counts as destructive for rm and write_file, that a declined call counts as declined, and that a failed or refused write is not destructive, and SHALL log `agent: tool outcome self-test (output like NOT RUN or error is not a decline) PASS` when all hold.
Source: kernel/src/agent.rs outcome_selftest, flags; kernel/src/main.rs

#### Scenario: Boot log
- **WHEN** the system boots, with or without a data disk
- **THEN** the boot log has the tool outcome self-test line with PASS
