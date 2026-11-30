## ADDED Requirements

### Requirement: JUDGE
`JUDGE` SHALL name the goal judge file, default models/decider-0.8b-judge-q8_0-v3.asmbin (the T103 tune of decider-0.8b exported with tools/export_weights.py, not in the repository); when the file exists `make iso` SHALL copy it into the ISO as boot/judge.asmbin and add it as a third module (module_string judge) to the ISO's limine.conf; when it does not exist the ISO has no judge.
Source: Makefile JUDGE, target iso; kernel/src/main.rs

#### Scenario: No judge file
- **WHEN** the user runs `make iso` without models/decider-0.8b-judge-q8_0-v3.asmbin
- **THEN** the ISO boots with the agent model and the embedder only, and `!set judge on` says no judge model is loaded
