## ADDED Requirements

### Requirement: Fault dump and halt
On a CPU exception or a kernel panic the system SHALL stop every CPU, print one fault dump to the serial console and the screen (the exception and its registers or the panic message, a backtrace, the active agent turn, agentd job and program run, the last 40 log lines, then `*** end of fault dump ... -> halt`) and SHALL not resume.
Source: kernel/src/fault.rs; kernel/src/idt.rs; kernel/src/main.rs

#### Scenario: Stack overflow
- **WHEN** kernel code overflows the boot stack, the run stack of a wasm or Python program or an AP stack
- **THEN** it faults on the guard page under that stack at once, and the dump names the stack

### Requirement: Fault dump in /var/lib/ringzero/crash
The system SHALL not write the disk during a fault; it SHALL keep the dump in RAM, and the next boot after a warm reset SHALL write it to /var/lib/ringzero/crash/last.txt and log `crash: the previous boot stopped on a fault; its dump is in /var/lib/ringzero/crash/last.txt`. After a power-off only the console dump remains.
Source: kernel/src/fault.rs boot_save; kernel/src/mem.rs init

#### Scenario: Fault, then a warm reset
- **WHEN** the kernel faults and the machine is reset without a power-off
- **THEN** `!cat /var/lib/ringzero/crash/last.txt` prints the dump the console showed
