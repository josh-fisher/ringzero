# Fault dump and halt (T112)

Question: when the kernel core faults, what does it leave behind, and does it stop cleanly? Scope from the T110
crash census (docs/research/CRASH_CENSUS.md): no runtime fault in 7859 eval-era turns, so a small dump-and-halt for
core faults plus guard pages under the kernel stacks; no resume after a fault, no LLM "surgeon".

Answer: a CPU exception or a Rust panic now stops every CPU and writes one dump, the same text on the serial line,
the screen and in RAM. After a warm reset the next boot saves it to `/var/lib/ringzero/crash/last.txt`. Stack
overflows on the boot stack, the run stack (wasm and MicroPython) and the AP stacks hit a guard page and say so.
All eight test faults dump, halt and are saved (tools/faulttest.py, below).

## What the dump holds

```
*** EXCEPTION vec=14 (#PF page fault) err=0x0 rip=0xffffffff800766b3 cr2=0xdeadb000 rsp=... cs=0x8 rflags=0x10046 lapic=0
rax=... rbx=... rcx=... rdx=...            (all 16 general registers)
stack overflow: cr2 is the guard page under the boot (BSP) stack     (only when cr2 is a guard page)
backtrace (frame pointers):
  #0  0xffffffff800766b3 ringzero_kernel::fault::test+0x173
  #1  0xffffffff80032259 ringzero_kernel::shell::run+0xb49
  #2  0xffffffff8008b614 kmain+0x3904
context: 53.088 s after boot, ringzero 0.1.1 (<edition>)
  agent turn: 12: what is on the disk?        (each slot only while it is active)
  agentd job: embed (idle)
  run: wasm rg -n latte /notes
log (last 40 lines):
  [   52.185] I agent: snapshot #0 41 MiB in a 1024 MiB pool, saved in 1615 ms (pool touched)
*** end of fault dump: all CPUs halted. After a warm reset (not a power-off) the next boot saves this dump to /var/lib/ringzero/crash/last.txt -> halt
```

A panic starts with `*** PANIC: <location and message>` and the panic handler's rsp and rbp instead of the
exception line and registers (the registers of the panic handler say nothing useful). The first line keeps the old
signatures (`*** EXCEPTION vec=`, `PANIC:`) that tools/crash_census.py looks for; `-> halt` now ends the dump, so
tools/boottest.py and tools/m8test.py stop at the end of the dump instead of at its first line.

- **Backtrace**: the kernel and MicroPython are now built with frame pointers (`-C force-frame-pointers=yes`,
  `-fno-omit-frame-pointer`). The walk checks every frame before reading it (8-aligned, canonical, mapped in the
  page tables, climbing the stack), stops at 32 frames, and never reads an unchecked address. Rust's prebuilt
  `core` has no frame pointers, so a chain can skip a `core` frame (seen: `core::fmt::write` kept, inlined closures
  gone).
- **Symbols**: Limine hands the kernel its own ELF file (ExecutableFileRequest); the dump looks each address up in
  `.symtab` (nearest function or asm label below it) with bounds-checked reads, and turns Rust legacy mangling into
  `a::b::c`. Cost: no build step, about 50 lines; the lookup is a linear scan of about 10700 symbols, done only
  while dumping. Names in the v0 scheme (`_RNv...`, e.g. `rust_begin_unwind`) and `$LT$`-style escapes print raw.
- **Context**: three slots, set while the thing runs and cleared after: the agent turn (number since boot and the
  user's text), the agentd idle job (name and why it was picked), and the program run (`wasm <argv>` or
  `python <name>`). No slot active: `shell`.
- **Log**: the last 40 lines of the klog ring.

## Never take a lock the faulting code may hold

- The faulting CPU claims the dump with one compare-and-swap. Another CPU that faults at the same time, and every
  CPU that receives the NMI, halts in the handler. A fault inside the dump itself prints one raw serial line
  (`*** nested fault during the fault dump: ... -> halt`) and halts.
- The other CPUs are stopped first: an NMI to all-but-self through the x2APIC ICR (Limine starts the APs in x2APIC
  mode; without x2APIC the end line says the others were not stopped), then a 10 ms wait.
- Serial: direct `out` to COM1 with a bounded wait on the line status register, not through the console's driver
  or its lock.
- Framebuffer and klog ring: their spin locks are forced open (the other CPUs are halted by then, so only the
  faulting code can have held them). `!fault locks` faults inside `log::last` and inside `println!`, with both locks
  held; the dump prints in full.
- No heap allocation and no formatting into heap strings on the dump path; exceptions run on a 32 KiB per-CPU IST
  stack.

## Persistence: a RAM area, not the disk

Writing `/var/lib/ringzero/crash/last.txt` during the fault was rejected: the FAT driver allocates from the kernel
heap and works under its own lock, and the fault may have come from a damaged heap or from inside the driver. A
write from that state can corrupt the volume, which is worse than losing a dump. A `try_lock` on the fs lock would
avoid a deadlock but not the corruption.

So the dump is also copied into a 64 KiB area kept out of the arena at the end of the largest usable memory region
(header: magic, length, FNV-1a of the text; the magic is written last). At boot, right after the disk is mounted,
a valid area is written to `/var/lib/ringzero/crash/last.txt`, the boot log says
`crash: the previous boot stopped on a fault; its dump is in /var/lib/ringzero/crash/last.txt`, and the magic is
cleared. The same address comes back on the next boot because Limine and the kernel lay out memory the same way for
the same build and RAM size; a different build or RAM size fails the magic or the checksum, and nothing is saved.

Limits: only a warm reset keeps RAM (QEMU `system_reset`, a reset button, Ctrl-Alt-Del on most firmware). After a
power-off or when the VM process is killed, only the console dump remains. A fault before the memory map is read
(the first milliseconds of boot) has no area and goes to the console only. The area costs at most 2 MiB of arena
(the arena end is 2 MiB aligned).

## Guard pages and IST stacks

| Stack | Before | Now |
|---|---|---|
| boot stack (BSP: boot, shell, agent) | Limine's 64 KiB | 128 KiB asked from Limine (StackSizeRequest); its lowest 4 KiB page unmapped (only when Limine answered the request) |
| run stack (wasm and MicroPython, 1 MiB, from the arena) | none: the M5b overflow ran into the arena | an unmapped page right below it |
| AP stacks (64 KiB each, in the kernel image) | none | each AP unmaps the lowest page of its own stack at start (60 KiB left) |
| exceptions | on the faulting stack | IST1, 32 KiB per CPU, in a TSS of our own GDT (code 0x08, data 0x10, one TSS per CPU) |

`mem::unmap_page` splits a 1 GiB or 2 MiB page into 512 smaller ones with the same flags (PAT moved to the 4 KiB
position) and clears the present bit of the guard page. The boot stack lives in the HHDM (1 GiB pages), the run
stack in the arena's 2 MiB identity map, so each guard costs a page table or two from the existing pool. The boot
log has one line: `fault: stack guard pages: boot stack yes, run stack yes, 7 AP stacks; exceptions on per-CPU IST
stacks`. Without IST stacks a guard page would not help: the CPU would push the #PF frame onto the same overflowed
stack, then double and triple fault into a silent reset.

## Tests

`make iso FAULTTEST=1` builds a test kernel whose shell takes `!fault KIND` (RINGZERO_FAULTTEST; the command does
not exist in a normal build, and the old hidden `!fault` hook is gone). tools/faulttest.py boots one guest (BIOS,
6 GiB, 8 CPUs, a scratch copy of the data disk) and for each kind types `!fault KIND`, checks the dump, checks that
a key typed afterwards gets no echo, does a warm reset and checks that the next boot saved the dump (its first line)
to `/var/lib/ringzero/crash/last.txt`.

| Kind | Fault | Dump | Halted | Saved after reset |
|---|---|---|---|---|
| pf | read of 0xdeadb000, #PF | yes, `fault::test` at #0 | yes | yes |
| de | div by 0, #DE | yes | yes | yes |
| ud | ud2, #UD | yes | yes | yes |
| gp | non-canonical read, #GP | yes | yes | yes |
| panic | `panic!` | yes, `core::panicking::panic_fmt`, `fault::test` | yes | yes |
| stack | unbounded recursion on the boot stack | yes, `stack overflow: ... boot (BSP) stack`, `fault::deep` | yes | yes |
| runstack | the same on the run stack | yes, `... run stack (wasm / MicroPython)` | yes | yes |
| locks | #PF with the log and console locks held | yes, full log lines | yes | yes |

Run on a GPU host with KVM (QEMU 8.2), 2B q8 ISO: 17/17 checks (8 dumps, 8 saves, the guard-page boot line) in
552 s; the first run's panic and locks checks failed on test expectations only (a symbol name the panic path does not
have, an inlined closure), fixed in the script and passed on a rerun (5/5).

On the normal build (no FAULTTEST): BIOS and UEFI boot tests reach the prompt with `SELFTEST PASS`, `!fault pf` is
an unknown command, `!run rztest check A "B C"` gives `rztest: PASS 20/20`, `!py print(6*7)` prints 42, `!cat
/var/lib/ringzero/crash/last.txt` prints the saved dump, and an agent turn ("list the files in /demo") runs its
tool call. Frame pointers cost one register in Rust and MicroPython code; the engine is asm and unchanged, and the
boot's decode bench and the rztest run time look the same as before [E: not measured side by side].

Not tested: an overflow of an AP stack (no hook runs code on an AP; the guard is in place, see the boot line), real
hardware, a fault with x2APIC off.

## Wasm and MicroPython faults (out of scope)

Kill-and-report for faults inside a run was left out, as T110 recommended. Today:

- **wasm**: wasmi traps (out-of-bounds memory, unreachable, division by zero in wasm, stack exhaustion of the wasm
  value stack, fuel) are contained: they end the run with `trap: ...` as a tool error. A bug in wasmi itself, or
  native recursion past the 1 MiB run stack, is a kernel fault: before T112 it ran into the arena (the M5b #GP),
  now it hits the run stack's guard page and dumps, then halts.
- **MicroPython**: Python exceptions, Ctrl-C and the time budget are contained (traceback, `aborted`), and its own
  stack check (`mp_stack_set_limit`, 32 KiB short of the run stack's end) raises RecursionError before the guard.
  `upy_fatal` (an internal MicroPython error) still panics, so it dumps and halts; so does any CPU exception in its C
  code.

So both runtimes contain the errors of the program they run, not their own bugs. Routing a CPU exception inside a
run back to the agent as a tool error stays a separate, low-priority task.
