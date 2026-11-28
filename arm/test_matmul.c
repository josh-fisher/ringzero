// test_matmul.c: kernel exactness and speed.
//   test_matmul           fixed pseudo-random inputs (same on every machine): the kernel under test vs ref.c,
//                         bit for bit, and an FNV hash of every output, so the AArch64 and the x86 run can be
//                         compared line by line. On x86-64 the kernel under test is engine/matmul.asm itself.
//   test_matmul -b [T]    GFLOP/s and GB/s of the AArch64 kernels, 1 thread and T threads (AArch64 only).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "rz.h"

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint64_t next(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static float unif(void) { return (float)((next() >> 40) * (1.0 / 16777216.0)) * 2.0f - 1.0f; }
static uint64_t fnv(const void *p, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull; const uint8_t *b = p;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

#ifdef __x86_64__
// engine/matmul.asm: the quantizer writes the kernel's own buffers q8_xq / q8_xs
extern void quantize_x_q8_0_to(const float *x, uint64_t K, int8_t *xq, float *xs);
extern void quantize_x_q8_0(const float *x, uint64_t K);
extern void matmul_q8_0_range(const void *W, const float *x, float *out, uint64_t K, uint64_t r0, uint64_t r1);
extern void matmul_set_fp16(uint64_t);
#define KERNEL "x86 engine/matmul.asm"
static void k_quant(const float *x, uint64_t K, int8_t *xq, float *xs) { quantize_x_q8_0_to(x, K, xq, xs); }
static void k_matmul(const void *W, const float *x, const int8_t *xq, const float *xs, float *o, uint64_t K,
                     uint64_t M) { quantize_x_q8_0(x, K); matmul_q8_0_range(W, x, o, K, 0, M); }
#else
#define KERNEL "arm/matmul.S"
static void k_quant(const float *x, uint64_t K, int8_t *xq, float *xs) { rz_quantize_q8_0(x, K, xq, xs); }
static void k_matmul(const void *W, const float *x, const int8_t *xq, const float *xs, float *o, uint64_t K,
                     uint64_t M) { (void)x; rz_matmul_q8_0_range(W, xq, xs, o, K, 0, M); }
#endif

static uint16_t rand_f16_scale(void) {  // positive normal fp16 in roughly [2^-14, 2^-2]: weight scales
    return (uint16_t)(((1 + next() % 13) << 10) | (next() & 1023));
}

static uint8_t *make_w(uint64_t M, uint64_t K, int q4) {
    uint64_t wb = q4 ? K / 2 : K, stride = wb + K / 16;
    uint8_t *w = aligned_alloc(64, (M * stride + 63) & ~63ull);
    for (uint64_t r = 0; r < M; r++) {
        uint8_t *row = w + r * stride;
        for (uint64_t i = 0; i < wb; i++) row[i] = q4 ? (uint8_t)next() : (uint8_t)(int8_t)((int)(next() % 255) - 127);
        uint16_t *sc = (uint16_t *)(row + wb);
        for (uint64_t b = 0; b < K / 32; b++) sc[b] = (b % 97 == 5) ? 0 : rand_f16_scale();  // some dead blocks
    }
    return w;
}

static void make_x(float *x, uint64_t K) {
    for (uint64_t i = 0; i < K; i++) x[i] = unif() * 3.0f;
    for (int i = 0; i < 32; i++) x[64 + i] = 0.0f;                  // all-zero block
    x[200] = 85.0f;                                                 // outlier
    for (int i = 0; i < 32; i++) x[256 + i] = unif() * 1e-30f;      // tiny (normal) block
    x[300] = 0.5f; x[301] = -0.5f;                                  // exact ties after scaling are rare; keep some
}

static int check(void) {
    static const uint64_t Ks[] = {2048, 6144, 2560, 9216};
    int bad = 0;
    for (int ki = 0; ki < 4; ki++) {
        uint64_t K = Ks[ki], M = 517;  // odd row count: exercises the last single row of the row-pair loop
        float *x = malloc(K * 4), *xs = malloc(K / 8), *rxs = malloc(K / 8);
        int8_t *xq = aligned_alloc(64, K), *rxq = aligned_alloc(64, K);
        make_x(x, K);
        k_quant(x, K, xq, xs); ref_quantize_q8_0(x, K, rxq, rxs);
        int qok = !memcmp(xq, rxq, K) && !memcmp(xs, rxs, K / 8);
        printf("K %5lu quantize       %s  fnv %016llx\n", (unsigned long)K, qok ? "exact" : "DIFF ",
               (unsigned long long)(fnv(rxq, K) ^ fnv(rxs, K / 8)));
        bad |= !qok;
        for (int q4 = 0; q4 < 2; q4++) {
            uint8_t *w = make_w(M, K, q4);
            const void *W = (const void *)((uintptr_t)w | (uintptr_t)q4);
            float *o = malloc(M * 4), *ro = malloc(M * 4);
            k_matmul(W, x, xq, xs, o, K, M);
            ref_matmul_q8_0_range(W, rxq, rxs, ro, K, 0, M);
            uint64_t nd = 0; for (uint64_t r = 0; r < M; r++) nd += memcmp(&o[r], &ro[r], 4) != 0;
            printf("K %5lu matmul %s  %s  fnv %016llx  (%lu/%lu rows differ)  out[0] %.9g\n", (unsigned long)K,
                   q4 ? "Q4_0" : "Q8_0", nd ? "DIFF " : "exact", (unsigned long long)fnv(ro, M * 4),
                   (unsigned long)nd, (unsigned long)M, ro[0]);
            bad |= nd != 0;
            free(w); free(o); free(ro);
        }
        free(x); free(xs); free(rxs); free(xq); free(rxq);
    }
    printf("%s vs ref.c: %s\n", KERNEL, bad ? "FAIL" : "PASS (bit exact)");
    return bad;
}

#ifndef __x86_64__
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
struct bj { const void *W; const int8_t *xq; const float *xs; float *o; uint64_t K, M; };
static void bjob(int tid, int n, void *a) {
    struct bj *j = a; uint64_t r0 = j->M * tid / n, r1 = j->M * (tid + 1) / n;
    rz_matmul_q8_0_range(j->W, j->xq, j->xs, j->o, j->K, r0, r1);
}
// set: NM matrices of M x K cycled (NM = 1: cache resident; NM large: DRAM streaming, like decode)
static void bench_one(const char *name, uint64_t M, uint64_t K, int q4, int NM, int thr) {
    uint8_t *w[64]; uint64_t stride = (q4 ? K / 2 : K) + K / 16;
    for (int i = 0; i < NM; i++) w[i] = make_w(M, K, q4);
    float *x = malloc(K * 4), *xs = malloc(K / 8), *o = malloc(M * 4); int8_t *xq = aligned_alloc(64, K);
    make_x(x, K); rz_quantize_q8_0(x, K, xq, xs);
    rz_pool_init(thr);
    double best = 1e9;
    for (int rep = 0; rep < 5; rep++) {
        int it = NM == 1 ? 50 : 4;
        double t0 = now();
        for (int k = 0; k < it; k++) for (int i = 0; i < NM; i++) {
            struct bj j = {(const void *)((uintptr_t)w[i] | (uintptr_t)q4), xq, xs, o, K, M};
            rz_pool_run(bjob, &j);
        }
        double t = (now() - t0) / (it * NM); if (t < best) best = t;
    }
    rz_pool_stop();
    printf("%-28s %s %2d thr %6.1f MB set: %7.1f GFLOP/s %6.1f GB/s  %8.1f us/matmul\n", name, q4 ? "Q4_0" : "Q8_0",
           thr, NM * M * stride / 1e6, 2.0 * M * K / best / 1e9, M * stride / best / 1e9, best * 1e6);
    for (int i = 0; i < NM; i++) free(w[i]);
    free(x); free(xs); free(o); free(xq);
}
static void bench(int thr) {
    for (int q4 = 0; q4 < 2; q4++) {
        int ts[2] = {1, thr};
        for (int t = 0; t < 2; t++) {
            bench_one("2048x2048 (L2 resident)", 2048, 2048, q4, 1, ts[t]);
            bench_one("12288x2048 gate_up x8 (DRAM)", 12288, 2048, q4, 8, ts[t]);
            bench_one("2048x6144 down x16 (DRAM)", 2048, 6144, q4, 16, ts[t]);
        }
    }
}
#endif

int main(int argc, char **argv) {
#ifdef __x86_64__
    matmul_set_fp16(1);
    (void)argc; (void)argv;
#else
    if (argc > 1 && !strcmp(argv[1], "-b")) { bench(argc > 2 ? atoi(argv[2]) : 8); return 0; }
#endif
    return check();
}
