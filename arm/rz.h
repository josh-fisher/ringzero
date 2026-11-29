// rz.h: the AArch64 engine kernels (arm/*.S), the scalar reference of the x86 kernels (ref.c), the thread pool.
#ifndef RZ_H
#define RZ_H
#include <stdint.h>
#include <stdlib.h>

// 64-byte aligned allocation; posix_memalign because Android's Bionic has aligned_alloc only from API 28
static inline void *rz_alloc64(size_t n) { void *p = 0; return posix_memalign(&p, 64, (n + 63) & ~(size_t)63) ? 0 : p; }

// arm/matmul.S (x86: engine/matmul.asm quantize_x_q8_0_to, matmul_q8_0_range / matmul_q4_0_range)
void rz_quantize_q8_0(const float *x, uint64_t K, int8_t *xq, float *xs);
void rz_matmul_q8_0_range(const void *W, const int8_t *xq, const float *xs, float *out, uint64_t K, uint64_t r0,
                          uint64_t r1);

// arm/math.S (x86: engine/math.asm, dot_f32_avx2, the FP16 KV helpers of transformer.asm)
float rz_dot_f32(const float *a, const float *b, uint64_t n);
void rz_rmsnorm(float *out, const float *x, const float *w, uint64_t n, float eps);
float rz_expf(float x);
void rz_silu_mul(float *out, const float *g, const float *up, uint64_t n);
void rz_silu(float *out, const float *x, uint64_t n);
void rz_f32_to_f16(uint16_t *dst, const float *src, uint64_t n);
float rz_dot_f16(const float *q, const uint16_t *k, uint64_t n);
void rz_saxpy_f16(float *o, const uint16_t *v, uint64_t n, float a);
// one Gated DeltaNet value head: S = dec * S; S += k (x) ((v - S^T k) * beta); o = S^T q   (S: [D][D] f32)
void rz_deltanet_head(float *S, const float *q, const float *k, const float *v, float dec, float beta, float *o,
                      uint64_t D);

// xmath.c: engine/math.asm exp_f64, log_f64, fast_sincos_f64 (scalar f64, explicit fma)
double rz_exp_f64(double x);
double rz_log_f64(double x);
void rz_sincos_f64(double x, double *s, double *c);

// ref.c: the x86 kernels' arithmetic in scalar C, written from engine/matmul.asm
float rz_f16(uint16_t h);
void ref_quantize_q8_0(const float *x, uint64_t K, int8_t *xq, float *xs);
void ref_matmul_q8_0_range(const void *W, const int8_t *xq, const float *xs, float *out, uint64_t K, uint64_t r0,
                           uint64_t r1);

// pool.c: persistent pthread workers; fn(tid, nthreads, arg) runs on tid 0 (caller) .. n-1
typedef void (*rz_job)(int tid, int n, void *arg);
void rz_pool_init(int n);
void rz_pool_run(rz_job fn, void *arg);
void rz_pool_stop(void);
int rz_pool_n(void);
int rz_ncpu(void);  // default thread count: online CPUs - 1
#endif
