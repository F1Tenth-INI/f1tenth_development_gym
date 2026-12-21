/* Shared by atmppi.c and mppi.c: layout of CarParameters.to_array() and branch-free float math that vectorizes. */
#ifndef VECMATH_H
#define VECMATH_H
#include <math.h>
#include <stdint.h>

#define P_MU 0
#define P_LF 1
#define P_LR 2
#define P_H 3
#define P_M 4
#define P_IZ 5
#define P_G 6
#define P_BF 7
#define P_CF 8
#define P_DF 9
#define P_EF 10
#define P_BR 11
#define P_CR 12
#define P_DR 13
#define P_ER 14
#define P_SERVO 15
#define P_SMIN 16
#define P_SMAX 17
#define P_SVMIN 18
#define P_SVMAX 19
#define P_AMIN 20
#define P_AMAX 21
#define P_VMIN 22
#define P_VMAX 23
#define P_VSW 24
#define P_SDL 25
#define P_CRR 26
#define P_VDEAD 27
#define P_CURVE 28
#define P_BRAKE 29
#define P_ACCEL 30
#define P_STEERM 31


/* ------------------------------------------------------------------ vectorized rollout
 * The same model as dyn_substep, evaluated for LANES rollouts at once (structure of arrays) so the compiler
 * vectorizes it (AVX2). libm calls do not vectorize, so exp, sin/cos, atan, atan2 and tanh are branch-free float
 * versions of the Cephes single-precision routines (about 1 ulp, as XLA's own vectorized math). */
#define LANES 16
#define VI static inline __attribute__((always_inline))
VI float v_max(float a, float b) { return a > b ? a : b; }
VI float v_min(float a, float b) { return a < b ? a : b; }
VI float v_exp(float x) {
    x = v_min(v_max(x, -87.3f), 88.3f);
    float n = floorf(x * 1.44269504088896341f + 0.5f);
    float r = x - n * 0.693359375f - n * -2.12194440e-4f;
    float z = r * r;
    float y = ((((1.9875691500e-4f * r + 1.3981999507e-3f) * r + 8.3334519073e-3f) * r + 4.1665795894e-2f) * r
               + 1.6666665459e-1f) * r + 5.0000001201e-1f;
    y = y * z + r + 1.0f;
    union { int32_t i; float f; } u = {.i = ((int32_t)n + 127) << 23};
    return y * u.f;
}
typedef struct { float s, c; } sc_t;
VI sc_t v_sincos(float x) {
    float ax = fabsf(x);
    int32_t j = (int32_t)(ax * 1.27323954473516f);
    j = (j + 1) & ~1;
    float y = (float)j;
    float r = ((ax - y * 0.78515625f) - y * 2.4187564849853515625e-4f) - y * 3.77489497744594108e-8f;
    float z = r * r;
    float ps = ((-1.9515295891e-4f * z + 8.3321608736e-3f) * z - 1.6666654611e-1f) * z * r + r;
    float pc = ((2.443315711809948e-5f * z - 1.388731625493765e-3f) * z + 4.166664568298827e-2f) * z * z - 0.5f * z + 1.0f;
    int swap = (j & 2) != 0;
    float sv = swap ? pc : ps, cv = swap ? ps : pc;
    float sq = (j & 4) ? -sv : sv;
    float cq = ((j + 2) & 4) ? -cv : cv;
    sc_t o; o.s = sq * copysignf(1.0f, x); o.c = cq;
    return o;
}
VI float v_atan(float x) {
    float ax = fabsf(x);
    int big = ax > 2.414213562373095f, mid = ax > 0.4142135623730950f;
    float num = big ? -1.0f : (mid ? ax - 1.0f : ax);
    float den = big ? ax : (mid ? ax + 1.0f : 1.0f);
    float t = num / den;
    float y0 = big ? 1.5707963267948966f : (mid ? 0.7853981633974483f : 0.0f);
    float z = t * t;
    float y = (((8.05374449538e-2f * z - 1.38776856032e-1f) * z + 1.99777106478e-1f) * z - 3.33329491539e-1f) * z * t + t;
    y = y + y0;
    return copysignf(y, x);
}
VI float v_atan2(float y, float x) {
    float a = v_atan(y / (x == 0.0f ? 1.0f : x));
    a = x < 0.0f ? a + (y >= 0.0f ? 3.14159265358979f : -3.14159265358979f) : a;
    float z = y > 0.0f ? 1.5707963267948966f : (y < 0.0f ? -1.5707963267948966f : 0.0f);
    return x == 0.0f ? z : a;
}
VI float v_tanh(float x) {
    float ax = fabsf(x);
    float z = x * x;
    float small = ((((-5.70498872745e-3f * z + 2.06390887954e-2f) * z - 5.37397155531e-2f) * z + 1.33314422036e-1f) * z
                   - 3.33332819422e-1f) * z * x + x;
    float e = v_exp(2.0f * v_min(ax, 9.0f));
    float large = 1.0f - 2.0f / (e + 1.0f);
    large = copysignf(large, x);
    return ax < 0.625f ? small : large;
}
VI float v_log(float x) { /* Cephes logf, x > 0 */
    union { float f; int32_t i; } u = {.f = x};
    int32_t e = ((u.i >> 23) & 0xff) - 126;
    u.i = (u.i & 0x007fffff) | 0x3f000000; /* mantissa in [0.5, 1) */
    float m = u.f;
    int small = m < 0.707106781186547524f;
    float ef = (float)e - (small ? 1.0f : 0.0f);
    m = small ? m + m - 1.0f : m - 1.0f;
    float z = m * m;
    float y = ((((((((7.0376836292e-2f * m - 1.1514610310e-1f) * m + 1.1676998740e-1f) * m - 1.2420140846e-1f) * m
                  + 1.4249322787e-1f) * m - 1.6668057665e-1f) * m + 2.0000714765e-1f) * m - 2.4999993993e-1f) * m
              + 3.3333331174e-1f) * m * z;
    y = y + -2.12194440e-4f * ef;
    y = y + -0.5f * z;
    return m + y + 0.693359375f * ef;
}
VI float v_sin(float x) { return v_sincos(x).s; }
VI float v_cos(float x) { return v_sincos(x).c; }
VI float v_tan(float x) { sc_t o = v_sincos(x); return o.s / o.c; }
VI float v_wrap(float a) { sc_t o = v_sincos(a); return v_atan2(o.s, o.c); }
VI float v_clip(float x, float lo, float hi) { float y = x < lo ? lo : x; return y > hi ? hi : y; }


/* Standard normal noise drawn in C (counter-based lowbias32 hash, Box-Muller): n values for call number counter. */
VI uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}
static inline void normal_noise(uint32_t seed, uint32_t counter, float *out, int n) {
    uint32_t base = hash32(seed ^ hash32(counter));
#pragma omp simd
    for (int i = 0; i < (n + 1) / 2; i++) {
        uint32_t h1 = hash32(base + 2u * (uint32_t)i), h2 = hash32(base + 2u * (uint32_t)i + 1u);
        float u1 = ((float)(h1 >> 8) + 0.5f) * (1.0f / 16777216.0f);
        float u2 = (float)(h2 >> 8) * (1.0f / 16777216.0f);
        float r = sqrtf(-2.0f * v_log(u1));
        sc_t a = v_sincos(6.28318530717958647f * u2);
        out[2 * i] = r * a.c;
        out[2 * i + 1] = r * a.s;
    }
}
#endif
