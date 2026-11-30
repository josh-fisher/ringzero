# Crash census (T110)

Question: how often does ringzero fault, where, and what should the fault triage task (T112) cover?

Answer in one line: in 8400 agent turns over 248 boots there is **no runtime fault in the eval era (T82-T99,
7859 turns)**. The only unplanned CPU exception on record came from a wasm app during M5b, and it halted the whole
OS. Contained stops (wasm time budget) happen at 1.3 per 1k turns and already reach the agent as a tool error. T112
should be small: a better dump-and-halt for core faults (plus a kernel stack guard page), and a narrow
kill-and-report path for faults inside wasm or MicroPython runs. An LLM "surgeon" has nothing to work on.

## Method

`tools/crash_census.py scan` walked every log we still have, read-only: the build box checkouts and worktrees
(their `build/` run dirs of T82-T99 tooleval / EVAL v2 runs, boot tests, memeval, T35 restore and M8 tests, the
`make run` outputs), `docs/spikes/*` raw outputs, the fleet work dirs on a GPU host, and the local repo. Files are
deduplicated by content and again by (size, boots, turns) across hosts, and a boottest stdout file is dropped when
its `timed.log` is there. `crash_census.py sum` prints the totals and every event.

- Boot: a `boot: Limine` line. Agent turn: a `ringzero[...]>` prompt with text that is not a `!cmd` or `/cmd`
  (shell and slash commands, such as the memeval `/index` runs, are not counted).
- Fault signatures: `*** EXCEPTION vec=...` (idt.rs, prints vector, error, RIP, CR2, then halts), `PANIC:`
  (main.rs panic handler, halts; `upy_fatal` ends here too), `model_init failed` / `M0 FAIL`.
- Hang signatures: tooleval `<<timeout>>` (600 s per prompt), m8test `stopped at step N`, boottest `CRASH` /
  `TIMEOUT`, fleet exit 124 / 137, and a serial log whose last boot does not end idle at a prompt.
- Contained stops: wasm `trap:`, `stopped: time budget exceeded`, `stopped: the kernel heap ran low`, MicroPython
  `aborted`.
- The docs were read for crashes whose logs are gone.

Excluded: the T99 run still in progress at census time (41 turns), and the `/fault` shell hook (a deliberate #PF,
2 boots in M1).

## Coverage

| Run family | Logs | Boots | Agent turns |
|---|---:|---:|---:|
| tooleval / EVAL v2 runs, T82-T99 | 126 | 135 | 7859 |
| T35 restore and M8 step tests | 18 | 18 | 465 |
| docs/spikes raw outputs (not already counted) | 6 | 6 | 18 |
| boot tests, milestone runs, `make run`, memeval | 63 | 89 | 58 |
| **Total** | **213** | **248** | **8400** |

Inside those turns the agent made 24500 tool calls, among them 1805 `run_wasm` and 2093 `run_code`. All runs are
QEMU/KVM on the build box, one CPU model. No log from real hardware.

## Events by origin

Rates are per 1k agent turns over the 8400 turns, unless stated.

| Origin | Event | Count | Rate | OS down? | Status |
|---|---|---:|---:|---|---|
| kernel core | CPU exception, panic | 0 | 0 | - | - |
| agentd / agent loop | fault, panic, hang | 0 | 0 | - | - |
| engine | runtime fault | 0 | 0 | - | - |
| engine | `model_init failed` at boot (4B Q4 in a 6 GiB guest) | 1 boot of 248 | - | yes, by design (no prompt) | config limit, BETA.md documents the 3G case |
| wasm app | #GP at a `ret` in wasmi `i64_mul_rri` (`!wasm rztest bench`, M5b) | 1 | 0.12 | **yes, halt** | fixed (portable-dispatch) |
| wasm app | kernel panic loading CPython in a 100 MiB heap build (M8, log not kept) | 1 [docs] | - | **yes, halt** | fixed (4x load check) |
| wasm app | trap: out of fuel during lazy translation (`!wasm rg`, M5b) | 1 | 0.12 | no, contained | fixed (0 fuel for translation) |
| wasm app | 60 s time budget stop, eval era | 10 | 1.27 (0.55% of `run_wasm` calls) | no, tool error to the agent | by design |
| run_code (MicroPython) | budget stop, abort, `upy_fatal` panic | 0 | 0 | - | - |
| run_code (MicroPython) | program error (traceback) | 1547 | 184 | no, tool error | model's code, not a fault |
| fs | fault, panic, hang | 0 | 0 | - | - |
| driver | fault, panic, hang | 0 | 0 | - | - |
| QEMU / host side | goal-bench transcript ends at an unanswered `[y/N]` (T64 spike) | 1 | - | no, OS was waiting for input | harness |
| QEMU / host side | tooleval timeout, boottest TIMEOUT, fleet 124/137 | 0 | 0 | - | - |
| unknown | unfinished serial log | 0 | 0 | - | - |

The `make run` logs end with `terminating on signal 15` after `M0 PASS`: that is the target's own timeout.

The MicroPython errors are 1086 ImportError (modules MicroPython lacks), 234 NameError, 152 SyntaxError and a few
others. They are the model's code failing, and the agent sees them. They matter for tool-call quality, not for
triage.

So the CPU-exception rate is 0 in the eval era and 1 in 8400 turns overall (0.12 per 1k), and every whole-OS crash
we know of (two) started in a wasm app.

## Reproducible items

- `run_wasm wc /dev/vda` stops at the 60 s budget in 3 runs (T92 f2-192, T93 r2-192, T98 tune-b-2-192): `wc`
  reads the whole block device.
- `run_wasm qjs` with no script opens the QuickJS REPL and stops at the budget in 2 runs (T93 f2-192, T94
  a1-2-192).
- Disk size questions ("how big is the disk?", "is the disk full?") answered with a python3 `shutil` / `statvfs` /
  `subprocess df` one-liner stop at the budget in 3 runs (T82 ref-4b, T92 f4-192, T95 4b-fast-0), and
  `python3 /demo/stats.py` once (cold CPython start).
- The M5b #GP was deterministic by cause (every wasm instruction added a native frame until the 1 MiB kernel stack
  ran into the arena); one log is kept.

All the repeats are contained budget stops: the agent's choice of program is wrong, the OS is fine. They belong to
tool-call work (routing disk questions to `df` / `/sys/block`, no bare REPLs), not to T112.

## What the data says about the fault paths

- Every exception halts (idt.rs). The dump has vector, error code, RIP, CR2, RSP, CS, RFLAGS and the LAPIC id,
  but no context: not which run was active, no backtrace, no last log lines, nothing on disk.
- wasm apps and MicroPython run in ring 0 inside the kernel, isolated only by the interpreter. A bug in wasmi, in
  MicroPython's C, or a stack overflow in them is a kernel fault and takes the OS down, as the M5b #GP did. Both
  known whole-OS crashes were this class.
- The M5b stack overflow did not fault at the stack's end: it ran into the arena and faulted later at an
  unrelated `ret`. A guard page under each kernel stack would turn that into an immediate, readable #PF.
- Budget and heap stops already work as kill-and-report (tool error, OS continues). Ctrl-C and deadlines cover
  hangs in runs; no agent-turn hang was seen, so a new watchdog is not needed.

## Recommendation for T112

1. **Dump-and-halt for core faults: yes, worth having, small.** Keep halting. Add to the dump: the active context
   (agent turn, agentd idle work, wasm run with its path, run_code), a frame-pointer backtrace (kernel built with
   frame pointers) and the last klog lines. Write it to `/var/lib/ringzero` only when the fs lock is free
   (try_lock), else console only, so the dump never deadlocks. Run #DF, #PF and #GP on IST stacks and add guard
   pages under the kernel and AP stacks. Cost [E] a day; value: the next fault is diagnosable from one log.
2. **Kill-and-report for isolated contexts: yes, but narrow.** Only when the fault RIP is in wasmi or MicroPython
   code, a run is active, and no kernel lock is held: return to the run's entry, free its memory, and report
   `trap: CPU exception #GP at ...` to the agent as a tool error. Route `upy_fatal` and allocation failures during a
   run through the same exit instead of `panic!`. Everything else falls back to dump-and-halt. This covers the only
   crash class ever seen, but it was seen twice in development and 0 times in 7859 eval turns, so it is low
   priority behind (1).
3. **"Pass" (continue after a fault): no.** No fault in the data is safe to step over.
4. **LLM surgeon: no.** There are zero runtime faults to triage, both real crashes were deterministic design bugs
   fixed by a one-line build setting or a size check, and running inference on a faulted kernel would trust state
   the fault may have corrupted.

## Limits

- Logs are what survived: run dirs were reused, so failed development runs are under-represented (the M8 panic is
  known only from the docs). The eval-era runs, which carry 94% of the turns, are complete.
- One virtual CPU model under QEMU/KVM; no real hardware, no UEFI firmware quirks beyond OVMF.
- Turns are agent turns; hours of shell and `/cmd` use (memeval, restore tests) add boots but no turns.

## T113: the T99 page fault on binary tool output

**Item.** T99 in-OS run, LoRA 2B q8, EVAL v2 fast item ds2-0534, "leggi 16 byte da /dev/random". The model called
`cat /dev/random` (refused: a device), then `run_wasm head -16 /dev/urandom`, which printed random bytes, then a
511-token `write_file(path=/tmp/output.txt, content=<those bytes>)` that the grammar reported as an unfinished call.
The kernel printed the `[tool] write_file(...)` line and halted:
`#PF err=0x0 rip=0xffffffff80046700 cr2=0xffffffff811f7000` (`docs/spikes/lora2b/inos/crash_ds2-0534.txt`).

**Where.** Symbols of the T99 kernel (the `/boot/kernel` of its ISO, not stripped): the RIP is
`<Console as fmt::Write>::write_str` + 0x40, the `movzbl (%r14)` of the `for ch in s.chars()` loop that draws on the
framebuffer. `cr2` is a page-aligned address in the kernel image range past the start of its last .bss symbol (`ap_stacks`): a
read (err 0), not a write.

**Root cause.** `SBuf::as_str` returned `from_utf8_unchecked`. The model's capture buffer and the tool result
buffer are SBufs filled with raw bytes (model tokens, program output), so invalid UTF-8 reached `&str`. `chars()`
trusts the lead byte: a 4-byte lead in the last 3 bytes steps the pointer past the end, the loop's `ptr == end`
test never matches, and it decodes memory until an unmapped page. The serial line printed first (its writer
works on bytes), the framebuffer loop faulted. Any model can reach this: it needs only a program that prints
binary and a model that copies it.

**T109 does not cover it.** T109 (`1b70fd0`) made the judge's copy of the result and call lossy, which fixed a
panic in the judge state clip. The `[tool] {call}` and `[tool] -> {result}` prints, `parse`, `trim` and every other
`as_str` user still got unchecked bytes.

**Repro on main (`529364d`).** A boot self-test with no model: the T99 bytes pushed into an SBuf as tokens arrive
(ending in a 4-byte lead, unfinished call), parsed, the call string built as `ask` builds it, and printed with
`println!` as the agent does. On main the boot stops at that line: the print never returns (the boot timed out after
180 s; the loop decoded mapped memory this time, where T99 ran into an unmapped page). Build box, one VM.

**Fix (`a868e4d`, shared code, `kernel/src/log.rs`).** `SBuf::push` turns each invalid byte into `?` and keeps an
unfinished sequence at the end for the next push (a token can split a char); `as_str` is checked and leaves out
an unfinished tail. All raw-byte entry points (`push`, `push_cut`, `write_str`) go through `push`; the one direct
`.n` write (the result truncation in `agent.rs`) is covered by the checked `as_str`. The two log rings that keep
`from_utf8_unchecked` are filled only from `&str`, so they stay valid.

**Regression test (`967d705`).** The parser self-test (`agent: tool-call parser self-test`) now runs that turn:
a char split over two tokens must join, invalid bytes must read as `?`, the call must be valid UTF-8 and a
bounded `chars()` walk must end exactly at the end. It is in every boot.

**Checks on the fix** (build box, 2B q8 ISO): BIOS and UEFI boots, every self-test PASS, the 2B golden self-test
PASS; with the data disk, `!run rztest check A "B C"` PASS 20/20 and `!run head -c 16 /dev/urandom` prints and
returns. The LoRA 2B replay of ds2-0534 took another path (memory on the disk changed the context) but reached
the same shape, a binary `run_wasm` result and a `write_file` with those bytes: both printed with `?` and the
turn went on to the confirmation. Not run: the full EVAL v2 in-OS sets.
