# T104: Jetson Xavier NX spike (arm/ engine + bare-metal feasibility)

Epic E7. Branch `t104-jetson`. Target: a Jetson Xavier NX developer kit on the LAN (Tegra194, 6 NVIDIA Carmel cores,
6.8 GB LPDDR4x shared by CPU and GPU, L4T R35.6 with its edk2-based UEFI firmware). Part 1 runs the AArch64 engine
from T79 (`arm/`, docs/ARM_SPIKE.md) in Linux userspace on the board. Part 2 is a study only: how the board boots,
what ringzero needs to run there bare metal, and a staged plan. Nothing on the board's boot path was changed and the
board was not rebooted.

Result in short:

- Carmel has **no dotprod** (no `sdot`), no i8mm, but has FP16 arithmetic. The T79 binary dies with SIGILL. A new
  `make NODOT=1` build replaces each `sdot` with `smull` / `smull2` / `addp` / `saddlp`, which gives the same int32
  lanes, so the numbers do not change.
- **M7 parity holds**: the logits of all 512 prompt positions are byte-identical to the x86 engine (same sha256 as
  the T79 reference) on the 2B Q4_0 and 2B Q8_0 files.
- **Speed is low**: 6.0 tok/s decode on the 2B Q4_0 and 5.4 tok/s on the 2B Q8_0 with 6 threads, against 44 and 37 on
  the M1 Max. The matmul kernel is compute bound on Carmel (about 5 GFLOP/s per core, 20 times below an M1 P core).
- **Bare metal looks feasible without flashing**: the UEFI firmware has a boot manager menu, a UEFI Shell, USB, PXE
  and HTTP boot entries, and hands over a device tree (no ACPI). A one-time boot of an EFI application from a USB
  stick needs no change to the boot entries. A stage 0 EFI application is built (`docs/spikes/jetson/hello-efi`) and
  waits for the user's OK before anyone boots it.

## Part 1: the engine on the Jetson (Linux userspace)

### CPU features

`/proc/cpuinfo` on all 6 cores (implementer 0x4e = NVIDIA, part 0x004 = Carmel, ARMv8.2):

```
Features : fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm dcpop
AT_HWCAP 0x11fff, AT_HWCAP2 0x0
```

| Feature | Present | What it means for the engine |
|---|---|---|
| `asimddp` (dotprod, `sdot` / `udot`) | **no** (HWCAP bit 20 clear) | the T79 kernel cannot run: SIGILL (exit 132, checked) |
| i8mm (`smmla`) | no | no change, the engine does not use it |
| `fphp` / `asimdhp` (FP16 arithmetic) | yes | unused: the engine converts FP16 to FP32 (`fcvtl`), which is base ARMv8 |
| `asimdrdm`, `atomics` (LSE), `dcpop` | yes | unused |
| SVE, SME, RNG (`RNDR`) | no | no `RNDR` matters for bare metal (wasm.rs uses `rdrand` on x86) |

The power mode is `MODE_20W_6CORE`: all 6 cores at 1.42 GHz (the cores can do 1.9 GHz in other modes), memory
clock 1600 MHz (about 51 GB/s peak).

### The non-dotprod path

`sdot vd.4s, vn.16b, vm.16b` adds, per 32-bit lane l, the 4 products of bytes 4l to 4l+3. Without it
(`arm/matmul.S`, `RZ_NODOT`):

```
smull   d.8h, w.8b, x.8b        // products of bytes 0-7, int16
smull2  t.8h, w.16b, x.16b      // bytes 8-15
addp    d.8h, d.8h, t.8h        // pair sums: bytes 0-1, 2-3, ... 14-15
saddlp  d.4s, d.8h              // lanes: bytes 0-3, 4-7, 8-11, 12-15 = the sdot lanes
```

Every product fits int16 (|w| <= 128, |x| <= 127) and so does a sum of two (<= 32512). Integer sums are exact, so
each int32 lane is exactly the `sdot` lane, and the float part after it (`scvtf`, `fmla`, the reduction) is not
touched. It needs one spare vector register (v13, free in the kernel). A first version with
`saddlp` twice and `addp .4s` (5 instructions) was 30% slower in decode (3.99 tok/s against 5.19 on the 2B Q4,
6 threads). The build is a compile flag: `make NODOT=1` (object dir `build-nodot`). The default build is unchanged.

### Build

Debian 13 container on the board, gcc 14.2, `make CC=gcc` and `make CC=gcc NODOT=1`. Both build without warnings.
The `asm.h` ELF macros work with the GNU assembler as they did with clang.

### Kernel exactness

`build-nodot/test_matmul` on the board: 12/12 exact against `ref.c`, with the same 12 FNV hashes as x86-64 and the
M1 (for example `K 2048 Q8_0 80174b81a639251c`, `K 9216 Q4_0 27911c2705e725ca`).

### M7 parity against the x86 engine

Same prompts and ids as T79 (512 tokens, logits of every position). The logits stream goes straight into
`sha256sum` (`rzfwd ... -o /dev/stdout`), and the hash is compared with the one T79 recorded for the x86 reference
(`arm/ref/x86_logits`, the unchanged x86 engine) and for the M1.

| Model file | Positions | sha256 of the logits | vs x86 | KLD | top-1 |
|---|---:|---|---|---:|---:|
| `qwen35-2b-q4_0-v4.asmbin` | 512 | `f1a3212a720d3470...6030fe508757cf6d5` | byte-identical | 0 | 100% |
| `qwen35-2b-q8_0-v3.asmbin` | 512 | `ba9bc24ca29f4845...3b00169fd7e89ec32` | byte-identical | 0 | 100% |

The 4B q4 file (3.4 GB) was not run. The board had about 5.9 GB available, but the LLM server running on the board loads its
models into the same shared RAM on first request, so a 3.4 GB mapping plus a model load could run the board out of
memory. The 2B files prove the point.

### Speed

`rzfwd MODEL ids -t T -g 65`: 36-token prompt token by token, then 64 greedy decode steps with the lm_head on every
step. The board was otherwise idle (its LLM server had no model loaded).

| Model | Threads | Prompt tok/s | Decode tok/s |
|---|---:|---:|---:|
| 2B Q4_0 (1.3 GB) | 1 | 1.75 | 1.34 |
| 2B Q4_0 | 2 | 3.40 | 2.62 |
| 2B Q4_0 | 4 | 6.28 | 4.98 |
| 2B Q4_0 | 6 | 7.55 | **5.98** |
| 2B Q8_0 (2.0 GB) | 1 | 1.71 | 1.34 |
| 2B Q8_0 | 4 | 6.23 | 4.83 |
| 2B Q8_0 | 6 | 6.49 | **5.39** |

The 512-token parity runs (logits at every position, 6 threads) took 5.6 tok/s on the 2B Q4 and 5.2 tok/s on the
2B Q8.

Against the M1 Max (docs/ARM_SPIKE.md, 8 threads, 2B Q8 37.4 tok/s, 2B Q4 44.1 tok/s), the Jetson is about 7 times
slower on the whole board and about 15 times slower per thread.

Matmul kernels (`test_matmul -b 6`):

| Shape | Format | 1 thread GFLOP/s (GB/s) | 6 threads GFLOP/s (GB/s) |
|---|---|---:|---:|
| 2048 x 2048 (cache) | Q8_0 | 5.4 (2.9) | 23.4 (12.4) |
| 12288 x 2048 gate+up, DRAM | Q8_0 | 5.0 (2.6) | 23.8 (12.6) |
| 2048 x 6144 down, DRAM | Q8_0 | 5.6 (3.0) | 24.7 (13.1) |
| 2048 x 2048 (cache) | Q4_0 | 5.2 (1.5) | 20.0 (5.6) |
| 12288 x 2048 gate+up, DRAM | Q4_0 | 5.2 (1.5) | 23.3 (6.6) |
| 2048 x 6144 down, DRAM | Q4_0 | 5.1 (1.4) | 27.4 (7.7) |

The cache-resident shape runs no faster than the DRAM ones, so the kernel is compute bound, not memory bound: about
34 cycles per row-pair block at 1.42 GHz, where the M1 needs about 6. The block is 3 loads, 16 integer instructions
for the four emulated `sdot` and 12 float instructions that exact x86 equivalence needs. On the M1 the same block is
19 instructions. Q8_0 moves twice the bytes of Q4_0 for the same compute here, so Q8 runs within 10% of Q4 on this board
(5.4 against 6.0 tok/s), where the M1 gains 18% from Q4.

What could make it faster, none of it tried here:

- Carmel's NEON scheduling: interleave two row pairs, or the four `smull` chains, to hide latency [E: 1.3x to 2x].
- A different exact integer path: `smull` + `sadalp` over 2 blocks before the float part would change the lane
  grouping, so it is exact only if the x86 reference changes too (as for i8mm in ARM_SPIKE.md).
- The GPU (Volta, 384 CUDA cores) is the board's real compute. It needs the NVIDIA stack, so it is out of reach for
  bare metal.

## Part 2: bare-metal feasibility (study only, nothing booted)

Read-only checks on the L4T host: `/sys/firmware/efi/efivars`, `/proc/device-tree`, `/proc/iomem`, `/boot`, `lsblk`,
`nvpmodel -q`. `efibootmgr` is not installed there. The EFI variables were read with `od`. Nothing was written.

### How the board boots

The boot chain is NVIDIA's: BootROM, MB1 / MB2 (on the SoC's boot partitions in eMMC / QSPI), then **UEFI**
(NVIDIA's edk2 fork, "L4T UEFI"), then **L4TLauncher** (`/boot/efi/EFI/BOOT/bootaa64.efi` on the ESP, partition 12 of
the NVMe disk), which reads `/boot/extlinux/extlinux.conf` and starts Linux (`/boot/Image` + `initrd`) as an EFI
stub.

| Item | Value |
|---|---|
| Firmware | L4T R35.6.4, UEFI firmware version string `v35.6.4`, 64-bit UEFI |
| Boot entries | 0000 Enter Setup, 0001 NVMe disk, 0002 eMMC, 0003 / 0004 PXE IPv4 / IPv6, 0005 / 0006 HTTP IPv4 / IPv6, 0007 BootManagerMenuApp, 0008 **UEFI Shell** |
| BootOrder | NVMe, eMMC, Setup, PXE, HTTP, menu, shell; BootCurrent = NVMe |
| Timeout | 5 s (the firmware waits 5 s for a key before it boots the first entry) |
| A/B | `BootChainFwCurrent` / `BootChainOsCurrent` variables exist: the firmware has A/B slots with failover |
| Hardware description | **device tree only**: the DTB is passed in the EFI configuration table, `/sys/firmware/fdt` exists, no `/sys/firmware/acpi` |
| Linux console | `console=ttyTCU0,115200`: the Tegra Combined UART (TCU) |

**Can we boot an EFI application without flashing? Yes, from what the firmware offers.** Three ways, from the
simplest:

1. **USB stick + boot manager menu.** A FAT32 stick with `EFI/BOOT/BOOTAA64.EFI` shows up as a removable device in
   the boot manager (press Esc or F11 during the 5 s window, on the serial console or on HDMI with a USB keyboard).
   Picking it is a one-time boot: BootOrder and the entries do not change. Unplug the stick and the board boots
   Linux as before.
2. **UEFI Shell** (entry 0008, from the same menu): `fs1:` then `rz-hello-aa64.efi` runs any file on the stick,
   also one time.
3. **HTTP boot** (entry 0005): the firmware can fetch an EFI file over the network, but it needs a DHCP server that
   hands out the boot URL. More setup, no stick.

A bricked board is unlikely: an EFI application cannot reach the boot partitions unless it writes them on purpose,
and ours writes nothing. Two real risks: a hang needs a power cycle, and the A/B failover in the firmware counts
failed boots [to verify]: several resets in a row before Linux comes up could make it switch to the other slot. So
keep the number of resets low and let Linux boot fully between tests.

**A reboot stops the user's services on the board** (an LLM server and a terminal multiplexer) for the length of the test plus about
1 minute of boot. That is why nothing was booted.

### What the hardware looks like to a kernel

From the device tree and `/proc/iomem`:

| Block | Tegra194 | Notes |
|---|---|---|
| CPU | 6 x Carmel, ARMv8.2, 3 clusters of 2 | NEON, FP16, no dotprod |
| Interrupts | GICv2 (`arm,cortex-a15-gic` compatible, GIC-400), distributor at 0x3881000 | SGIs for the wake IPI, PPI for the timer |
| Timer | ARM generic timer (`arm,armv8-timer`) | replaces the LAPIC timer, TSC and PIT |
| SMP | PSCI 1.0 over SMC | `CPU_ON` starts a core; Limine does this for us |
| Console | TCU (`nvidia,tegra194-tcu`): a mailbox to the SPE coprocessor, which owns the physical debug UART | UART-C (0x0c280000) is disabled in the DT because the SPE drives it |
| Other UARTs | UART-A at 0x3100000 (`nvidia,tegra186-hsuart`, 8250/16550 register layout with 4-byte stride), on the 40-pin header | a plain 16550 MMIO driver works, but it is not the debug console |
| RAM | about 6.8 GB in several ranges between 0x80000000 and 0x280000000, with firmware holes | the UEFI memory map has the exact list |
| Storage | NVMe (PCIe), 16 GB eMMC (SoC boot partitions), USB 3 | |
| Display | HDMI / DP through the firmware's GOP framebuffer | Linux turns `efifb` off; the GOP is there while UEFI runs |

So the console question has two answers: **UEFI ConOut** while boot services run (goes to the serial console and to
HDMI), then after boot services either the **TCU mailbox** (write a 32-bit word with up to 3 bytes, a byte count and
a flush bit into an HSP shared mailbox register, as Linux `tegra-tcu.c` does; the mailbox address comes from the DT)
or the **GOP framebuffer** that Limine hands over, which `console.rs` already draws on. UART-A as a 16550 is a third,
on the 40-pin header (pins 8 and 10 on the developer kit [to verify]).

### Limine on AArch64

Limine 11.2.1 (the version `make iso` uses) ships `BOOTAA64.EFI`. On AArch64 it loads an ELF kernel, drops to EL1
with the MMU on and the higher half mapped, and serves the same requests as on x86: memory map, HHDM, modules (the
`.asmbin` files from the stick, as `limine.conf` does today), framebuffer, MP (cores started through PSCI) and the
device tree blob. The `limine` crate (0.5) supports AArch64. So the boot path of ringzero carries over: same
`limine.conf`, a different kernel ELF, the model as a module in RAM.

### What in kernel/src is x86 only

| x86 today | File | AArch64 replacement |
|---|---|---|
| Target `x86_64-unknown-none`, `OUTPUT_FORMAT(elf64-x86-64)` | `.cargo/config.toml`, `linker.ld` | `aarch64-unknown-none` (Rust tier 2), aarch64 linker script |
| NASM engine linked by `build.rs` (`math`, `matmul`, `transformer`, `prefill`, `tokenizer`, `cpu`, `smp`: 6200 lines) | `build.rs`, `engine.rs` | `arm/matmul.S` + `arm/math.S` (done, exact), the forward pass of `arm/rzfwd.c` made freestanding, plus the parts T79 left out: tokenizer, chat template, top-p sampler, batched prefill |
| `enable_avx_fpu` (CR0 / CR4 / XCR0), `xgetbv` | `engine/cpu.asm`, `main.rs` | `CPACR_EL1.FPEN = 0b11` (Limine may leave FP trapped) |
| `cpuid` (raw-cpuid) for the banner, `/proc/cpuinfo` | `main.rs`, `procfs.rs` | `MIDR_EL1`, `ID_AA64ISAR0_EL1` and friends |
| IDT, ISR stubs, `cr2` in the fault dump, `lidt` | `idt.rs`, `sys.rs` | `VBAR_EL1` vector table, `ESR_EL1` / `FAR_EL1` |
| x2APIC through MSRs, PIT calibration, TSC (`rdtsc`), deadline timer, wake IPI | `smp.rs` | GICv2 (GICD / GICC MMIO), generic timer (`CNTPCT_EL0`, `CNTV_*`), SGI as the wake IPI |
| AP worker loop | `engine/smp.asm` | a spin-on-generation loop like `arm/pool.c`, without pthreads, with `wfe` / `sev` |
| 4-level paging walk via `cr3` | `mem.rs` | `TTBR0/1_EL1`, `TCR_EL1`, `MAIR_EL1` (4 KiB granule, same 4 levels); Limine's HHDM stays |
| COM1 16550 on port 0x3f8 (`uart_16550` with `PioBackend`) | `console.rs` | TCU mailbox, or UART-A through the crate's MMIO backend |
| PS/2 keyboard (ports 0x60 / 0x64) | `kbd.rs` | none: input from the serial console |
| PCI config through ports 0xcf8 / 0xcfc, virtio-blk | `blk.rs`, `procfs.rs` | no virtio on real hardware: ECAM + an NVMe driver, or RAM only |
| CMOS RTC (0x70), ACPI poweroff (0x604), reset (0x64) | `sys.rs` | PSCI `SYSTEM_OFF` / `SYSTEM_RESET`; time from the generic timer |
| `rdrand` | `wasm.rs` | no `RNDR` on Carmel: seed from the timer counter (or the Tegra RNG) |
| `cli; hlt` | several | `msr daifset, #0xf; wfi` |

What carries over unchanged: the shell, the file systems on top of a block device, agentd, the memory stores, wasmi,
MicroPython (C), snapshots (the format is the engine's state), and everything in `/proc`, `/sys`, `/dev` that does not
read x86 registers.

### Staged plan

Smallest first. Efforts are for one person who knows the code [E]. Every stage that boots the board needs the user's
OK first, because it stops the services on the board.

| # | Stage | Effort [E] | Risks | What the user does |
|---|---|---|---|---|
| 0 | **Hello from an EFI app** (built: `docs/spikes/jetson/hello-efi`). Prints firmware, EL, CPU features, timer, the UEFI memory map, DTB / ACPI tables, returns to the firmware on a key | done, 0.5 day to test | none known: it keeps boot services and writes nothing | FAT32 USB stick, HDMI + USB keyboard (or the serial console), one reboot, pick the stick in the boot menu |
| 1 | **Limine + an aarch64 kernel: hello on the console after boot services**. aarch64 target and linker script, `kmain` from Limine, FP enable, exception vectors, TCU or framebuffer output | 2-3 days | the TCU mailbox protocol needs a test on the board; without output a hang is blind (keep the framebuffer as the fallback) | serial cable to the debug UART (3.3 V USB-TTL adapter, 115200 8N1) strongly advised from here on |
| 2 | **Memory map and heap**: Limine memory map, the HHDM, `mem.rs` page tables on TTBR, `linked_list_allocator` | 1-2 days | firmware reserved holes in RAM (they are in the map) | reboot per test |
| 3 | **The engine on one core**: freestanding forward pass (`rzfwd.c` without libc, or ported to Rust), model as a Limine module, the golden self-test against the logits sha256 of this spike | 3-5 days | 2 GB module load from USB at boot; stays compute bound (6 tok/s range) | the model file on the stick |
| 4 | **SMP**: Limine MP (PSCI), GICv2, generic timer, SGI wake, the worker loop | 2-3 days | Carmel cluster topology for a fair row split; PSCI quirks | none |
| 5 | **Storage and model load**: RAM only first (the Limine module is already that); then NVMe over PCIe for a writable disk | 0 / 4-6 days | NVMe is the user's Linux disk: a dedicated partition or a second disk only, never the root file system | decide which disk ringzero may write |
| 6 | **Shell**: tokenizer and sampler on ARM (T79 item 2), serial input in place of PS/2, `/proc` from ARM registers | 2-3 days | none special | serial cable for input (or a USB keyboard, which needs an XHCI driver: weeks, not days) |

Total to a shell on the Jetson with RAM-only models: about 3 weeks [E], plus the ARM engine items from
docs/ARM_SPIKE.md (prefill, tokenizer).

What the user must do physically, once:

- a USB stick (FAT32, any size above 4 GB once the model goes on it);
- HDMI monitor and USB keyboard for stage 0, or the serial console;
- from stage 1, a 3.3 V USB-to-serial adapter on the debug UART pins of the carrier board (pinout in the carrier
  board manual) [to verify which header], 115200 8N1;
- a reboot into the boot menu for every test, and a power cycle if a test hangs.

### Is the Jetson the right first AArch64 target?

Partly. For: real UEFI with a menu, a shell and USB boot (no flashing), a DT, GICv2 and PSCI (the simplest ARM
interrupt and SMP setup), 6.8 GB of RAM, and the user owns it. Against: the console is the TCU mailbox, not a plain
UART; the cores lack dotprod and run the engine at about 6 tok/s; the board runs the user's services, so every test
costs them downtime. QEMU `virt` (GICv2 or v3, PL011, PSCI, AAVMF UEFI) on the build box would let stages 1 to 4
run without touching the board, with the Jetson as the hardware check after each stage.

## Files

| File | What |
|---|---|
| `arm/matmul.S` | `RZ_NODOT`: `sdot` emulation for cores without dotprod |
| `arm/Makefile` | `make NODOT=1` |
| `docs/spikes/jetson/run_engine.sh` | build, exactness, parity hash and tok/s on the board |
| `docs/spikes/jetson/hello-efi/` | stage 0 EFI application (`cargo build --release --target aarch64-unknown-uefi`) |
| `docs/spikes/jetson/qemu_hello.sh` | smoke test of the EFI app under QEMU virt + AAVMF on the build box (not run yet, see below) |
| `docs/spikes/jetson/usb_stick.md` | how to put it on a stick and boot it once, after the user's OK |
