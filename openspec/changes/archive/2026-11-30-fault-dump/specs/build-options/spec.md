## ADDED Requirements

### Requirement: FAULTTEST
`FAULTTEST=1` SHALL build a test kernel (RINGZERO_FAULTTEST) whose shell takes `!fault KIND` with KIND one of pf, de, ud, gp, panic, stack, runstack or locks, each triggering that fault; without it the command SHALL not exist (`unknown command`).
Source: Makefile FAULTTEST, target kernel; kernel/src/fault.rs TEST; kernel/src/shell.rs

#### Scenario: Normal build
- **WHEN** the user types `!fault pf` on an ISO built without FAULTTEST
- **THEN** the shell answers that the command is unknown
