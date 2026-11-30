## Why
The T110 crash census (docs/research/CRASH_CENSUS.md) found no runtime fault in 7859 eval-era agent turns; the two
whole-OS crashes on record started in wasm apps, and one of them (a stack overflow) faulted far from its cause. A
CPU exception printed one line and a panic one log line: no registers, no backtrace, no context, nothing kept. T112
makes the next kernel-core fault diagnosable from one dump, and still halts: nothing continues after a fault.

## What Changes
- On a CPU exception or a Rust panic: the other CPUs stop (NMI), and one dump goes to the serial console (direct
  port writes) and the framebuffer: vector, error code, RIP, CR2, RSP, the general registers, a frame-pointer
  backtrace symbolized from the kernel ELF, the active agent turn, agentd job and wasm / Python run, and the last 40
  log lines. Then every CPU halts.
- The dump is also copied into a reserved RAM area; after a warm reset the next boot writes it to
  /var/lib/ringzero/crash/last.txt and logs a line. The disk is never written during the fault.
- Exceptions run on per-CPU IST stacks (own GDT and TSS). Guard pages under the boot stack (now 128 KiB), the run
  stack of wasm and MicroPython and each AP stack turn an overflow into an immediate, labelled page fault.
- Kernel and MicroPython built with frame pointers.
- `make iso FAULTTEST=1` builds a test kernel with `!fault pf|de|ud|gp|panic|stack|runstack|locks`; the old hidden
  `!fault` is gone from normal builds.

## Impact
- kernel/src/fault.rs (new), idt.rs, smp.rs, mem.rs, main.rs, console.rs, log.rs, upy.rs, wasm.rs, agent.rs,
  agentd.rs, shell.rs; kernel/.cargo/config.toml, kernel/build.rs; Makefile; tools/faulttest.py.
- Specs: unix-tree, build-options.
