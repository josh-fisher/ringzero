// math.S: AArch64 NEON port of the engine's vector kernels (engine/math.asm, engine/matmul.asm, transformer.asm):
//   float rz_dot_f32(const float *a, const float *b, uint64 n)            dot_f32_avx2 order (4 acc x 8 lanes, FMA)
//   void  rz_rmsnorm(float *out, const float *x, const float *w, uint64 n, float eps)            rmsnorm_avx2
//   float rz_expf(float x)                     fast_expf (Cody-Waite + degree 6 Horner, flush below -87.34 to 0)
//   void  rz_silu_mul(float *out, const float *g, const float *up, uint64 n)   silu_mul_avx2: ((g*num)/(1+e))*up
//   void  rz_silu(float *out, const float *x, uint64 n)                        the same with up = 1
//   void  rz_f32_to_f16(uint16 *dst, const float *src, uint64 n)              KV store, round to nearest even
//   float rz_dot_f16(const float *q, const uint16 *k, uint64 n)                attention score (dot_f16_avx2)
//   void  rz_saxpy_f16(float *o, const uint16 *v, uint64 n, float a)          o += a * v (saxpy_f16_avx2)
//   void  rz_deltanet_head(float *S, const float *q, const float *k, const float *v, float dec, float beta,
//                          float *o, uint64 D)                                deltanet_head_avx2, D = 128
// n: a multiple of 32 for the dots and the norm, of 8 for the rest. Only v0-v7 and v16-v31 are used.
#include "asm.h"

    .text

// 32 floats per step: acc_j (v(2j), v(2j+1)) += a[8j..8j+7] * b[8j..8j+7]
.macro DOT_STEP la, lb
    ld1     {v16.4s, v17.4s, v18.4s, v19.4s}, [\la], #64
    ld1     {v20.4s, v21.4s, v22.4s, v23.4s}, [\la], #64
    ld1     {v24.4s, v25.4s, v26.4s, v27.4s}, [\lb], #64
    ld1     {v28.4s, v29.4s, v30.4s, v31.4s}, [\lb], #64
    fmla    v0.4s, v16.4s, v24.4s
    fmla    v1.4s, v17.4s, v25.4s
    fmla    v2.4s, v18.4s, v26.4s
    fmla    v3.4s, v19.4s, v27.4s
    fmla    v4.4s, v20.4s, v28.4s
    fmla    v5.4s, v21.4s, v29.4s
    fmla    v6.4s, v22.4s, v30.4s
    fmla    v7.4s, v23.4s, v31.4s
.endm

// (a0 + a1) + (a2 + a3), lo + hi (vextractf128 + vaddps), two vhaddps -> s0
.macro DOT_REDUCE
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v1.4s, v1.4s, v3.4s
    fadd    v4.4s, v4.4s, v6.4s
    fadd    v5.4s, v5.4s, v7.4s
    fadd    v0.4s, v0.4s, v4.4s
    fadd    v1.4s, v1.4s, v5.4s
    fadd    v0.4s, v0.4s, v1.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
.endm

.macro ZERO8
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v4.4s, #0
    movi    v5.4s, #0
    movi    v6.4s, #0
    movi    v7.4s, #0
.endm

FUNC rz_dot_f32
    ZERO8
    lsr     x2, x2, #5
    cbz     x2, 2f
1:  DOT_STEP x0, x1
    subs    x2, x2, #1
    b.ne    1b
2:  DOT_REDUCE
    ret

// out = (x * (1 / sqrt(ss / n + eps))) * w      (x0 out, x1 x, x2 w, x3 n, s0 eps)
FUNC rz_rmsnorm
    fmov    w7, s0                      // eps (v0-v7 are the accumulators)
    mov     x4, x1
    mov     x5, x1
    lsr     x6, x3, #5
    ZERO8
1:  DOT_STEP x4, x5
    subs    x6, x6, #1
    b.ne    1b
    DOT_REDUCE
    ucvtf   s1, x3
    fdiv    s0, s0, s1                  // mean(x^2)
    mov     w4, #0x3f800000
    fmov    s2, w4
    fmov    s1, w7
    fadd    s0, s0, s1                  // + eps
    fsqrt   s0, s0
    fdiv    s0, s2, s0                  // inv_rms
    lsr     x6, x3, #3
2:  ld1     {v16.4s, v17.4s}, [x1], #32
    ld1     {v18.4s, v19.4s}, [x2], #32
    fmul    v16.4s, v16.4s, v0.s[0]
    fmul    v17.4s, v17.4s, v0.s[0]
    fmul    v16.4s, v16.4s, v18.4s
    fmul    v17.4s, v17.4s, v19.4s
    st1     {v16.4s, v17.4s}, [x0], #32
    subs    x6, x6, #1
    b.ne    2b
    ret

// fast_expf constants: v24 lo, v25 hi, v26 log2e, v27 ln2 hi, v28 ln2 lo, v29 one, v30 / v31 scratch
.macro EXP_CONST
    adr     x9, Lexpc
    ld1r    {v24.4s}, [x9], #4
    ld1r    {v25.4s}, [x9], #4
    ld1r    {v26.4s}, [x9], #4
    ld1r    {v27.4s}, [x9], #4
    ld1r    {v28.4s}, [x9], #4
    ld1r    {v29.4s}, [x9], #4
    ld1     {v20.4s, v21.4s}, [x9]      // c6 c5 c4 c3 | c2 . . .
.endm

// \o = fast_expf(\i), uses v16-v19 (\i kept)
.macro EXPV o, i
    fcmge   v19.4s, \i\().4s, v24.4s    // mask x >= lo
    fmax    v16.4s, \i\().4s, v24.4s
    fmin    v16.4s, v16.4s, v25.4s
    fmul    v17.4s, v16.4s, v26.4s
    frintn  v17.4s, v17.4s              // kf = rint(x * log2e)
    fmls    v16.4s, v17.4s, v27.4s      // r = x - kf * ln2h (fused)
    fmls    v16.4s, v17.4s, v28.4s      //   - kf * ln2l      (ln2l is negative, as in the engine)
    dup     v18.4s, v20.s[0]            // c6
    dup     \o\().4s, v20.s[1]
    fmla    \o\().4s, v18.4s, v16.4s    // c5 + c6 r
    dup     v18.4s, v20.s[2]
    fmla    v18.4s, \o\().4s, v16.4s
    dup     \o\().4s, v20.s[3]
    fmla    \o\().4s, v18.4s, v16.4s
    dup     v18.4s, v21.s[0]
    fmla    v18.4s, \o\().4s, v16.4s
    mov     \o\().16b, v29.16b
    fmla    \o\().4s, v18.4s, v16.4s
    mov     v18.16b, v29.16b
    fmla    v18.4s, \o\().4s, v16.4s    // p
    fcvtzs  v17.4s, v17.4s
    movi    v16.4s, #127
    add     v17.4s, v17.4s, v16.4s
    shl     v17.4s, v17.4s, #23         // 2^k
    fmul    \o\().4s, v18.4s, v17.4s
    and     \o\().16b, \o\().16b, v19.16b
.endm

FUNC rz_expf
    EXP_CONST
    dup     v0.4s, v0.s[0]
    EXPV    v1, v0
    fmov    s0, s1
    ret

// out[i] = ((g * num) / (1 + e)) * up, e = exp(-|g|), num = g < 0 ? e : 1   (x0 out, x1 g, x2 up or 0, x3 n)
FUNC rz_silu_mul
    EXP_CONST
    lsr     x3, x3, #2
    cbz     x3, 2f
1:  ld1     {v0.4s}, [x1], #16
    fabs    v1.4s, v0.4s
    fneg    v1.4s, v1.4s
    EXPV    v2, v1                      // e
    fcmlt   v3.4s, v0.4s, #0.0
    bsl     v3.16b, v2.16b, v29.16b     // num
    fmul    v3.4s, v0.4s, v3.4s
    fadd    v2.4s, v2.4s, v29.4s
    fdiv    v3.4s, v3.4s, v2.4s
    cbz     x2, 3f
    ld1     {v4.4s}, [x2], #16
    fmul    v3.4s, v3.4s, v4.4s
3:  st1     {v3.4s}, [x0], #16
    subs    x3, x3, #1
    b.ne    1b
2:  ret

FUNC rz_silu
    mov     x3, x2
    mov     x2, #0
    BSYM    rz_silu_mul

FUNC rz_f32_to_f16
    lsr     x2, x2, #3
    cbz     x2, 2f
1:  ld1     {v0.4s, v1.4s}, [x1], #32
    fcvtn   v0.4h, v0.4s
    fcvtn2  v0.8h, v1.4s
    st1     {v0.8h}, [x0], #16
    subs    x2, x2, #1
    b.ne    1b
2:  ret

// 4 accumulators of 8 lanes as dot_f32, k converted from fp16
FUNC rz_dot_f16
    ZERO8
    lsr     x2, x2, #5
    cbz     x2, 2f
1:  ld1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x0], #64
    ld1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x0], #64
    ld1     {v24.8h, v25.8h, v26.8h, v27.8h}, [x1], #64
    fcvtl   v28.4s, v24.4h
    fcvtl2  v29.4s, v24.8h
    fmla    v0.4s, v16.4s, v28.4s
    fmla    v1.4s, v17.4s, v29.4s
    fcvtl   v28.4s, v25.4h
    fcvtl2  v29.4s, v25.8h
    fmla    v2.4s, v18.4s, v28.4s
    fmla    v3.4s, v19.4s, v29.4s
    fcvtl   v28.4s, v26.4h
    fcvtl2  v29.4s, v26.8h
    fmla    v4.4s, v20.4s, v28.4s
    fmla    v5.4s, v21.4s, v29.4s
    fcvtl   v28.4s, v27.4h
    fcvtl2  v29.4s, v27.8h
    fmla    v6.4s, v22.4s, v28.4s
    fmla    v7.4s, v23.4s, v29.4s
    subs    x2, x2, #1
    b.ne    1b
2:  DOT_REDUCE
    ret

FUNC rz_saxpy_f16
    lsr     x2, x2, #3
    cbz     x2, 2f
1:  ld1     {v1.8h}, [x1], #16
    ld1     {v2.4s, v3.4s}, [x0]
    fcvtl   v4.4s, v1.4h
    fcvtl2  v5.4s, v1.8h
    fmla    v2.4s, v4.4s, v0.s[0]
    fmla    v3.4s, v5.4s, v0.s[0]
    st1     {v2.4s, v3.4s}, [x0], #32
    subs    x2, x2, #1
    b.ne    1b
2:  ret

// deltanet_head_avx2 order, per 64-column half c: kv = sum_i k[i] * S[i][c] (FMA, undecayed S);
// delta = (v - dec * kv) * beta; then per row S' = fma(k[i], delta, dec * S), o = fma(q[i], S', o).
// x0 S [128][128], x1 q, x2 k, x3 v, s0 dec, s1 beta, x4 o (D fixed at 128, as in the engine)
.macro DELTA r, off
    ldr     q0, [x13, #\off]
    fmul    v\r\().4s, v\r\().4s, v7.s[0]
    fsub    v0.4s, v0.4s, v\r\().4s
    fmul    v0.4s, v0.4s, v7.s[1]
    str     q0, [x14, #\off]
.endm
// 8 columns of one row: S' = fma(k, delta, dec * S), store, o = fma(q, S', o)
.macro UPD r1, r2, off
    ldp     q0, q1, [x10, #\off]
    ldp     q2, q3, [x14, #\off]
    fmul    v0.4s, v0.4s, v7.s[0]
    fmul    v1.4s, v1.4s, v7.s[0]
    fmla    v0.4s, v2.4s, v4.s[0]
    fmla    v1.4s, v3.4s, v4.s[0]
    stp     q0, q1, [x10, #\off]
    fmla    v\r1\().4s, v0.4s, v5.s[0]
    fmla    v\r2\().4s, v1.4s, v5.s[0]
.endm
.macro ZACC
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0
.endm
FUNC rz_deltanet_head
    sub     sp, sp, #512                // delta scratch
    ins     v7.s[0], v0.s[0]            // v7 = [dec, beta]
    ins     v7.s[1], v1.s[0]
    mov     x9, #0                      // column half byte offset: 0, 256
1:  ZACC
    add     x10, x0, x9                 // &S[0][c]
    mov     x11, x2
    mov     x12, #128
2:  ldr     s6, [x11], #4               // k[i]
    ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x10], #64
    fmla    v16.4s, v0.4s, v6.s[0]
    fmla    v17.4s, v1.4s, v6.s[0]
    fmla    v18.4s, v2.4s, v6.s[0]
    fmla    v19.4s, v3.4s, v6.s[0]
    ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x10], #64
    fmla    v20.4s, v0.4s, v6.s[0]
    fmla    v21.4s, v1.4s, v6.s[0]
    fmla    v22.4s, v2.4s, v6.s[0]
    fmla    v23.4s, v3.4s, v6.s[0]
    ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x10], #64
    fmla    v24.4s, v0.4s, v6.s[0]
    fmla    v25.4s, v1.4s, v6.s[0]
    fmla    v26.4s, v2.4s, v6.s[0]
    fmla    v27.4s, v3.4s, v6.s[0]
    ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x10], #64
    fmla    v28.4s, v0.4s, v6.s[0]
    fmla    v29.4s, v1.4s, v6.s[0]
    fmla    v30.4s, v2.4s, v6.s[0]
    fmla    v31.4s, v3.4s, v6.s[0]
    add     x10, x10, #256              // next row (512 B), same half
    subs    x12, x12, #1
    b.ne    2b
    add     x13, x3, x9                 // v + c
    add     x14, sp, x9                 // delta + c
    DELTA   16, 0
    DELTA   17, 16
    DELTA   18, 32
    DELTA   19, 48
    DELTA   20, 64
    DELTA   21, 80
    DELTA   22, 96
    DELTA   23, 112
    DELTA   24, 128
    DELTA   25, 144
    DELTA   26, 160
    DELTA   27, 176
    DELTA   28, 192
    DELTA   29, 208
    DELTA   30, 224
    DELTA   31, 240
    ZACC
    add     x10, x0, x9
    mov     x11, x2
    mov     x15, x1
    mov     x12, #128
3:  ldr     s4, [x11], #4               // k[i]
    ldr     s5, [x15], #4               // q[i]
    UPD     16, 17, 0
    UPD     18, 19, 32
    UPD     20, 21, 64
    UPD     22, 23, 96
    UPD     24, 25, 128
    UPD     26, 27, 160
    UPD     28, 29, 192
    UPD     30, 31, 224
    add     x10, x10, #512
    subs    x12, x12, #1
    b.ne    3b
    add     x13, x4, x9                 // o + c
    st1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x13], #64
    st1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x13], #64
    st1     {v24.4s, v25.4s, v26.4s, v27.4s}, [x13], #64
    st1     {v28.4s, v29.4s, v30.4s, v31.4s}, [x13], #64
    add     x9, x9, #256
    cmp     x9, #512
    b.ne    1b
    add     sp, sp, #512
    ret

    .p2align 4
Lexpc:
    .float -87.3365447504000, 88.3762626647949, 1.4426950408889634, 0.693359375, -0.000212194440, 1.0
    .float 0.0013888889225199819, 0.008333333767950535, 0.0416666679084301, 0.1666666716337204, 0.5, 0, 0, 0
