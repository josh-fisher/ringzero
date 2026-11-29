# T79: ARM spike (AArch64 NEON + dotprod)

Epic E4 (ARM engine). Branch `t79-arm`, all new code under `arm/`. The x86 kernel build is unchanged. This is the
first step: the engine's math on AArch64, in userspace, on an Apple M1 Max (NEON and dotprod, no i8mm, no SME). It
reads the same `.asmbin` files as the x86 engine.

Result in one line: a full Qwen3.5 forward pass runs on the M1 from an unchanged `.asmbin`. Its logits are
**byte-identical** to the x86 engine's for every position of a 512-token prompt on the 2B Q8_0 and 2B Q4_0 files, and
of a 256-token prompt on the 4B q4 file, so the M7 gate gives KLD 0 and top-1 100%. With 8 threads, decode runs at 37
tok/s on the 2B Q8, 44 tok/s on the 2B Q4 and 19 tok/s on the 4B q4.

## Upstream (alesha-pro/llm.asm)

Checked on 2026-11-28: the main branch (the only branch) has no ARM code, and no issue asks for ARM. The only ARM
work is open PR #1, "Add native ARM64 Qwen3 inference with OpenCode and Metal", from a third-party fork
(benmarten/llm.asm, branch `arm64-qwen3-port`). It is C++ with NEON intrinsics (`arm64/main.cpp`) plus an optional
Metal matvec, for **Qwen3-0.6B only**: no Qwen3.5, no DeltaNet, no Q4_0, macOS only. It does not try to match the
x86 numbers. The license would allow reuse (MIT, compatible with our GPL-2.0-or-later), but nothing fits: different
model, C++ instead of assembly, and a different goal. Nothing was taken from it.

## What is ported

| x86 (engine/) | AArch64 (arm/) | Form | Check |
|---|---|---|---|
| `quantize_x_q8_0_to` (matmul.asm) | `rz_quantize_q8_0` (matmul.S) | asm | bit exact |
| `matmul_q8_0_range`, `matmul_q4_0_range` | `rz_matmul_q8_0_range` (Q4_0 via the same bit-0 pointer tag) | asm | bit exact |
| `dot_f32_avx2` | `rz_dot_f32` (math.S) | asm | end to end |
| `rmsnorm_avx2` | `rz_rmsnorm` | asm | end to end |
| `fast_expf_avx2` | `rz_expf` and the `EXPV` macro | asm | end to end |
| `silu_mul_avx2` (also SiLU and the sigmoid gate formula) | `rz_silu_mul`, `rz_silu` | asm | end to end |
| FP16 KV store, `dot_f16_avx2`, `saxpy_f16_avx2` (transformer.asm) | `rz_f32_to_f16`, `rz_dot_f16`, `rz_saxpy_f16` | asm | end to end |
| `deltanet_head_avx2` (the recurrence) | `rz_deltanet_head` | asm | end to end |
| `exp_f64`, `log_f64`, `fast_sincos_f64` | `xmath.c` | C, op for op with `fma` | end to end |
| `transformer_forward`, `deltanet_layer`, `deltanet_heads_range`, `gqa_attn_range`, `softmax_avx2`, `conv4_step_avx2`, RoPE, `model_init` (v3 / v4 header, descriptor table, Q4 slot tags, untied lm_head) | `rzfwd.c` | C | end to end |
| `smp.asm` thread pool (APs) | `pool.c` (pthreads, caller is thread 0) | C | end to end |

"End to end" means the kernel is checked through the forward pass: if any of them differed in one bit, the logits
would differ.

Not ported:

- Batched prefill (`prefill.asm`, `matmul_q8_0_batch_range`, the AVX-VNNI path). The prompt goes through token by
  token, which is exact but slower.
- The tokenizer (`tokenizer.asm`) and the chat template. Token ids come from the x86 engine's own BPE
  (`arm/ref/x86_logits` writes them). Detokenizing (id to bytes) is done in C.
- The top-p sampler (`sample_top_p`). `rzfwd -g` decodes greedily.
- The multi-stream kernel (`matmul_q4v_range`), snapshots, and everything else that belongs to the kernel, not the
  engine.

## Correctness

### Kernels: x86 vs scalar reference vs AArch64

`arm/ref.c` is the x86 arithmetic in scalar C, written from `engine/matmul.asm`: per row, 4 accumulators of 8 lanes,
block b to accumulator b mod 4, one `fmaf` per lane and block with scale = fp32(fp16 weight scale) x activation
scale, then the `vaddps` / `vhaddps` / `vextractf128` reduction order. The quantizer uses `amax * f32(1/127)`,
`127 / amax`, round to nearest even, saturating packs and the clamp at -127. `arm/test_matmul` builds fixed
pseudo-random inputs (the same on every machine) for K = 2048, 6144, 2560 and 9216 (all K of the 2B and 4B files),
517 rows (odd, so the last single row of the row-pair loop is covered). The inputs include dead blocks (scale 0), an
all-zero activation block, an outlier and a block of 1e-30 values. The test compares the kernel under test with
ref.c bit for bit and prints an FNV hash of each output.

| Run | Kernel under test | Result |
|---|---|---|
| x86-64, the build box (`make x86-ref`) | `engine/matmul.asm` itself (nasm, the kernel's flags) | 12/12 exact |
| macOS arm64, M1 Max | `arm/matmul.S` | 12/12 exact |
| Linux aarch64 ELF (Alpine container on the M1, clang + musl) | `arm/matmul.S` | 12/12 exact |

All three print the same 12 hashes, for example `K 2048 Q8_0 80174b81a639251c`, `K 9216 Q4_0 27911c2705e725ca`.
So the NEON kernels give the x86 kernels' outputs bit for bit.

Known corner where they would differ (not hit by real activations): a block whose |max| is below about 3.7e-37 makes
`127 / amax` overflow to infinity. `vcvtps2dq` then returns 0x80000000 (so -127 after the clamp), while `fcvtns`
saturates to +127 or gives 0 for NaN.

### Forward pass: the M7 gate against the x86 engine

Reference: `arm/ref/x86_logits.c` links the unchanged x86 engine (`engine/*.asm` with the kernel's flags
`-DBARE_METAL -DFAST_Q8=1 -DQWEN35=1 -DKV_F16`) into a Linux userspace program on the build box. It stubs the five
kernel imports (`sys_mmap_anon` and friends), tokenizes a text file with the engine's BPE, runs `transformer_forward`
per token (1 thread) and writes the logits of every position. `arm/rzfwd -o` writes the same file on the M1.
`arm/m7_compare.py` computes KLD and top-1 agreement over the first `argmax_limit` logits.

Prompt: 512 tokens of English prose and Python (the start of docs/M7_Q4_RESULT.md, then tools/m8test.py). Positions
are scored from 0 to 511, so attention covers 1 to 512 keys, including every softmax tail length.

| Model file | Positions | Logits vs x86 | KLD mean | top-1 |
|---|---:|---|---:|---:|
| `qwen35-2b-q8_0-v3.asmbin` | 512 | byte-identical (sha256 `ba9bc24c...89ec32` on both machines) | 0 | 100% |
| `qwen35-2b-q4_0-v4.asmbin` (q4all) | 512 | byte-identical (sha256 `f1a3212a...7cf6d5`) | 0 | 100% |
| `qwen35-4b-q4_0mlp-v4.asmbin` (`QUANT=q4`: MLP Q4_0, the rest Q8_0; DeltaNet 16 K / 32 V heads) | 256 | byte-identical (sha256 `ff355deb...7c2b92`) | 0 | 100% |
| 36-token prompt, 2B Q8 | 36 | byte-identical (`cmp`) | 0 | 100% |

One step on the way is worth recording. With libm's `exp`, `log1p`, `cos` and `sin` for the RoPE angles and the
DeltaNet decay / beta, positions 0 to 364 matched and everything from 365 on differed: one value rounded differently
in the last bit, and the change carried forward through the KV cache and the DeltaNet state. Before that, a
first version with the DeltaNet recurrence in plain C (decay before the k.S sum, no FMA) and a sequential softmax
sum gave KLD 0.0008 and top-1 97.2% on 36 tokens. Following the engine op for op (`deltanet_head_avx2`'s order,
softmax's 8-lane sum, the engine's f64 polynomials in `xmath.c`) removed every difference.

## Performance on the M1 Max

The Mac was doing other work during every run (load average 6 to 7 on 10 cores), so these numbers are lower bounds.

Matmul kernels (`arm/test_matmul -b 8`; "DRAM" sets cycle 8 or 16 matrices, 214 MB for Q8, so the weights stream
from memory as in decode):

| Shape | Format | 1 thread GFLOP/s (GB/s) | 8 threads GFLOP/s (GB/s) |
|---|---|---:|---:|
| 2048 x 2048 (4.5 MB, cache) | Q8_0 | 102 (54) | 208 (110) |
| 12288 x 2048 gate+up, 8 matrices | Q8_0 | 93 (50) | 155 (82) |
| 2048 x 6144 down, 16 matrices | Q8_0 | 68 (36) | 166 (88) |
| 2048 x 2048 (2.4 MB, cache) | Q4_0 | 74 (21) | 133 (37) |
| 12288 x 2048 gate+up, 8 matrices | Q4_0 | 71 (20) | 195 (55) |
| 2048 x 6144 down, 16 matrices | Q4_0 | 65 (18) | 155 (44) |

One P core runs about 100 GFLOP/s on Q8: one row-pair block (2 x 32 int8 MACs) is 19 NEON instructions (3 loads,
4 `sdot`, and 12 for the per-block float part, `movi` / `scvtf` / `fmla`, that exact x86 equivalence needs). Q4_0
adds 8 unpack instructions per row-pair block, so it is slower per FLOP but reads 47% fewer bytes.

Forward pass (`arm/rzfwd MODEL ids -t T -g 65`: 64 greedy decode steps after a 36-token prompt, lm_head on every
step):

| Model | 1 thread | 4 threads | 8 threads |
|---|---:|---:|---:|
| 2B Q8_0 (2.0 GB) decode tok/s | 20.2 | 33.1 | **37.4** |
| 2B Q4_0 q4all (1.3 GB) decode tok/s | 18.3 | 40.7 | **44.1** |
| 4B q4 (3.4 GB) decode tok/s | | | **19.3** |

The prompt with logits at every position (the M7 runs) took 31 to 37 tok/s at 8 threads. For comparison, the x86
engine does 34 tok/s on the 2B Q8 and 19-21 tok/s on the 4B q4 in the 8 vCPU KVM guest (INFO.md), and the userspace reference above does 19.6
tok/s on one x86 thread of the build box. 37.4 tok/s x 2.0 GB of weights per token (the tied lm_head included) is
about 75 GB/s. The M1 Max CPU cluster can stream about 200 GB/s [E], so decode is limited by the per-core kernel speed
and by the pool's barriers (about 120 per token), not by memory.

## Design choices

**One source, two object formats.** `arm/asm.h` has `FUNC name` (a leading `_` and no `.type` on Mach-O, `.type
%function` on ELF) and `BSYM` for tail calls. Things that differ between the two assemblers are avoided: `;` is a
comment on Mach-O and a statement separator on ELF, so only `//` comments are used. Local labels are numeric. The
only data label is `Lexpc`, inside `.text` and reached with `adr`. The sources follow AAPCS64: x18 is never touched
(it is the platform register on Apple and on Android), x16 / x17 are used only as scratch inside leaf functions, and
the matmul saves d8-d15 because it needs all 32 vector registers. The build flag is `-march=armv8.2-a+dotprod`, and
the same `.S` files assemble with `-target aarch64-linux-android24` (checked with Apple clang).

**Register blocking: 256-bit AVX2 against 128-bit NEON.** An AVX2 row keeps 4 ymm accumulators. On NEON each one is
two q registers (lanes 0-3 and 4-7), so one row needs 8. The 32 NEON registers hold the accumulators of **two rows**
(v16-v31), the activation block (v0-v1), both rows' weights (v2-v5), the integer sums (v6-v9) and the 4-block scale
vectors (v10-v12). Each activation block is loaded once per row pair. An odd last row runs with row B = row A, and its
result is not stored. Rows are split between threads in even counts, so a pair never straddles two threads. Each row
gives the same result whatever the split, as on x86.

**Why dotprod gives the same integers.** `sdot vd.4s, vn.16b, vm.16b` adds, per 32-bit lane, the 4 products of
bytes 4l to 4l+3. That is the same grouping as the x86 `vpmaddubsw` + `vpmaddwd(1)` pair, which yields 8 int32 lanes
of 4 consecutive bytes for a 32-byte block. Two `sdot` give lanes 0-3 and 4-7. The integer sums are exact on both
(on x86 the int16 pair sums stay below 2 x 127 x 127 < 32767). After that, `scvtf` + `fmla` by element is the same
`vcvtdq2ps` + `vfmadd231ps` with one rounding, and the reduction is spelled out to the same order. Q4_0 is the same
kernel with a 16-byte load, `ushr #4` / `and #0x0f` and `sub #8`: low nibbles are elements 0-15 and high nibbles are
16-31, as in the x86 `Q4_1ROW_4BLK`.

**Threading.** `pool.c` keeps persistent pthread workers that spin on a generation counter (and yield after 2000
spins; since T107 the caller's wait for the workers yields the same way, and `rzfwd` without `-t` uses the online
CPUs minus one, docs/research/UPSTREAM_PERF_PORT.md). Thread 0 is the caller, as the BSP is in `smp.asm`. The jobs are the x86 ones: matmul row ranges, attention
heads and DeltaNet value heads. The split is static and even, so on an M1 Max with 8 P cores and 2 E cores (and
other load) a slow core holds up the step. See the remaining work list.

## Android and Linux

The NDK is not installed on this Mac, so no Android binary was built here. What was checked:

- `arm/matmul.S` and `arm/math.S` assemble to ELF objects with `clang -target aarch64-linux-android24
  -march=armv8.2-a+dotprod`.
- The whole tree builds and runs as a Linux aarch64 ELF (Alpine 3.21 container on the M1, clang, musl):
  `test_matmul` passes with the same 12 hashes. That is the ELF side of every macro.
- Allocation uses `posix_memalign` (Bionic has `aligned_alloc` only from API 28). The code needs only pthreads,
  `mmap` and libm.

Commands for the Android build and a run on a phone (dotprod is in Cortex-A55 / A75 and newer: most phones since
2018):

```sh
# NDK r26 or newer (Android Studio SDK Manager, or the zip / dmg from developer.android.com/ndk)
make -C arm android NDK=$HOME/Library/Android/sdk/ndk/<version>     # -> arm/build-android/{test_matmul,rzfwd}
adb push arm/build-android/test_matmul arm/build-android/rzfwd /data/local/tmp/
adb shell /data/local/tmp/test_matmul           # expect the 12 hashes of the table above and PASS
adb shell /data/local/tmp/test_matmul -b 4      # kernel GFLOP/s on the phone
adb push models/qwen35-2b-q4_0-v4.asmbin prompt.ids /data/local/tmp/
adb shell /data/local/tmp/rzfwd /data/local/tmp/qwen35-2b-q4_0-v4.asmbin /data/local/tmp/prompt.ids -t 4 -g 32
```

`make android` runs `$(NDK)/toolchains/llvm/prebuilt/*/bin/clang -target aarch64-linux-android24`. On a Mac where the
Command Line Tools linker rejects the newest SDK's `.tbd` files ("unknown architecture arm64e.x1-macos"), point
`SDKROOT` at an older SDK for `make`.

## Optional paths for later

- **i8mm (`smmla`, FEAT_I8MM; Apple M2 and newer, Cortex-A510 / A710 and newer).** `smmla` multiplies a 2x8 by an 8x2
  int8 tile into 2x2 int32, so it needs 2 activation rows to be useful. That makes it a fit for batched prefill (B
  tokens x weight rows) and multi-stream decode, not single-token decode. Its lanes sum 8 consecutive bytes, while
  the x86 sequence converts 8 lane sums of 4 bytes each to float, so exact equivalence needs either a split back
  into 4-byte lanes (which costs the gain) or a new reference sequence that the x86 batch kernel also follows. Not
  testable on an M1.
- **SME (FEAT_SME; Apple M4, some Armv9.2 cores).** Streaming SVE with the ZA tile: `smopa` does int8 outer products
  into int32 tiles, the same idea as i8mm at a much larger size. A good match for prefill and batches. Decode stays
  bandwidth and latency bound, so it gains little there [E]. Streaming mode has its own register state and entry /
  exit cost, so a kernel would run whole matmuls in streaming mode. Not testable on an M1.

## Remaining work (to restart epic E4 from here)

| # | Item | Estimate |
|---|---|---|
| 1 | Batched prefill: port `prefill.asm` and `matmul_q8_0_batch_range` (B tokens per weight pass), bit exact against x86, as for decode | 3-4 days [E] |
| 2 | Tokenizer (`tokenizer.asm` BPE, chat template) and the top-p sampler, so the ARM build runs without the x86 tool | 1-2 days [E] |
| 3 | Runtime CPU feature check (`getauxval(AT_HWCAP) & HWCAP_ASIMDDP` on Linux / Android, `sysctl hw.optional.arm.FEAT_DotProd` on macOS) and a non-dotprod fallback for older cores (the fallback exists since T104 as the compile-time `make NODOT=1`, exact, see docs/research/JETSON_SPIKE.md; the runtime switch is still open) | 0.5 day [E] |
| 4 | Decode speed: dynamic row chunks (P and E cores, big.LITTLE on phones), fewer pool barriers per layer, a lighter float tail per block if an exact form exists, prefetch tuning. Goal: 100+ GB/s on the M1 Max, about 50+ tok/s on the 2B Q8 [E] | 2-3 days [E] |
| 5 | Android: build with the NDK, run the commands above on a phone, thread pinning, a 1.3 GB (2B Q4) or 3.4 GB (4B q4) mmap on phone RAM | 2-3 days with a device [E] |
| 6 | The forward pass in assembly (as `transformer.asm` on x86), if the ARM engine must also be asm end to end; today the orchestration is C | 3-5 days [E] |
| 7 | i8mm batch kernel (needs i8mm hardware) | 2-3 days [E] |
| 8 | SME kernels (needs M4-class hardware) | 1 week [E] |

Items 1 to 5 give an ARM engine with the x86 decode and prefill features and its exact numbers: about 2 to 3 weeks [E].

## Files

| File | What |
|---|---|
| `arm/asm.h` | symbol / ABI macros for Mach-O and ELF |
| `arm/matmul.S` | Q8_0 quantizer, Q8_0 / Q4_0 matmul (NEON + sdot) |
| `arm/math.S` | dot, rmsnorm, expf, SiLU, FP16 KV helpers, DeltaNet head |
| `arm/xmath.c` | the engine's f64 exp / log / sincos |
| `arm/ref.c` | scalar reference of the x86 matmul arithmetic |
| `arm/pool.c` | pthread pool |
| `arm/rzfwd.c` | the Qwen3.5 forward pass, `.asmbin` v3 / v4 loader, greedy decode |
| `arm/test_matmul.c` | kernel exactness (also against the x86 kernel) and benchmark |
| `arm/ref/x86_logits.c` | x86 engine in Linux userspace: reference ids and logits |
| `arm/m7_compare.py` | KLD / top-1 between two logits files |
| `arm/Makefile` | `make`, `make android NDK=...`, `make x86-ref` (x86-64 Linux with nasm) |
