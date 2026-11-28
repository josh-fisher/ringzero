// xmath.c: the engine's scalar f64 helpers (engine/math.asm exp_f64, log_f64, fast_sincos_f64), op for op with
// explicit fma, so the RoPE angles and the DeltaNet decay / beta round to the same floats as on x86. libm differs
// in the last bit now and then: in a 512-token run that was enough to change the logits from position 365 on.
#include <math.h>
#include <string.h>
#include "rz.h"

static double bits(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }

double rz_exp_f64(double x) {  // range reduction + degree 10 Horner
    double k = nearbyint(x * 1.44269504088896340736);
    double r = fma(-k, 0.69314718055994530942, x);
    r = fma(-k, 0.0, r);
    static const double c[] = {0.00000027557319223986, 0.00000275573192239859, 0.00002480158730158730,
                               0.00019841269841269841, 0.00138888888888888889, 0.00833333333333333333,
                               0.04166666666666666667, 0.16666666666666666667, 0.5, 1.0, 1.0};
    double p = c[0];
    for (int i = 1; i < 11; i++) p = fma(p, r, c[i]);
    return p * bits((uint64_t)((int64_t)k + 1023) << 52);
}

double rz_log_f64(double x) {
    uint64_t u; memcpy(&u, &x, 8);
    int64_t e = (int64_t)((u >> 52) & 0x7ff) - 1023;
    double m = bits((u & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull);
    if (!(m < 1.4142135623730951)) { m *= 0.5; e++; }
    double t = (m - 1.0) / (m + 1.0), u2 = t * t;
    static const double c[] = {0.07692307692307692308, 0.09090909090909090909, 0.11111111111111111111,
                               0.14285714285714285714, 0.2, 0.33333333333333333333, 1.0};
    double p = c[0];
    for (int i = 1; i < 7; i++) p = fma(p, u2, c[i]);
    p = p * t; p = p + p;
    return fma((double)e, 0.69314718055994530942, p);
}

void rz_sincos_f64(double x, double *s, double *c) {
    double q = nearbyint(x * 0.63661977236758134308);
    double r = fma(-q, bits(0x3FF921FB54400000ull), x);
    r = fma(-q, bits(0x3DD0B4611A626331ull), r);
    double r2 = r * r;
    double sp = -0.00000002505210838544;
    sp = fma(sp, r2, 0.00000275573192239859); sp = fma(sp, r2, -0.00019841269841269841);
    sp = fma(sp, r2, 0.00833333333333333333); sp = fma(sp, r2, -0.16666666666666666667); sp = fma(sp, r2, 1.0);
    sp = sp * r;
    double cp = -0.00000027557319223986;
    cp = fma(cp, r2, 0.00002480158730158730); cp = fma(cp, r2, -0.00138888888888888889);
    cp = fma(cp, r2, 0.04166666666666666667); cp = fma(cp, r2, -0.5); cp = fma(cp, r2, 1.0);
    switch ((int64_t)q & 3) {
    case 0: *s = sp; *c = cp; break;
    case 1: *s = cp; *c = -sp; break;
    case 2: *s = -sp; *c = -cp; break;
    default: *s = -cp; *c = sp; break;
    }
}
