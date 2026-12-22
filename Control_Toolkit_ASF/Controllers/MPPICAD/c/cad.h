/* CAD (Convex Attention Dynamics) residual over the Pacejka model, inference in C (race/controllers/cad.py trains it).
 *
 * The same computation as the torch reference (CADModel.predict in race/controllers/cad.py, = models.CAD of the
 * thesis experiments, one-step Gaussian, last 3 states):
 *   x   = [r, v_x, v_y, delta, steer, accel] of the states t-2, t-1, t (oldest first), commands = the ones applied
 *         during those steps;  xn = (x - xm) / xs
 *   q   = W2 relu(W1 xn + b1) + b2                                   (encoder, 18 -> hidden -> dim)
 *   k_m = exp(-||q - K_m|| / T),  w_m = k_m / dens_m,
 *   mu = sum_m w_m (V_m - c) / max(sum_m w_m, 1e-12) + c,  c = plain mean of the stored V  (networks.LLD:
 *   _key_weights + _shared_neighbor_gaussian; with no weight at all mu = c)
 *   correction = mu * ys + ym:  [yaw rate, v_x, heading, body-frame dx, dy] added after the Pacejka step.
 * K (memory keys, the encoded stored transitions), V (their normalized residuals) and dens (kernel mass of each key
 * over the memory) are computed by the trainer and published here; queries are evaluated for LANES rollouts at once.
 * exp is the vectorized Cephes exp of vecmath.h; arguments below -87 give 0 (torch: a denormal, same result after
 * the normalization up to 1e-38).
 */
#ifndef CAD_H
#define CAD_H
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "vecmath.h"

#define CAD_NIN 18
#define CAD_NOUT 5
#define CAD_HMAX 64
#define CAD_DMAX 32
#define CAD_D 20     /* embedding dimension, fixed at compile time (the best setting; the loops vectorize) */

typedef struct {
    int M, d, h;
    float T;
    float W1[CAD_HMAX * CAD_NIN], b1[CAD_HMAX], W2[CAD_DMAX * CAD_HMAX], b2[CAD_DMAX];
    float xm[CAD_NIN], xs[CAD_NIN], ym[CAD_NOUT], ys[CAD_NOUT];
    float *K;       /* (M, d) */
    float *V;       /* (M, 5) normalized residuals */
    float *dens;    /* (M,) */
    float vshift[CAD_NOUT];   /* plain mean of V (computed at publish) */
} CadModel;

typedef struct {
    CadModel *live, *next;
    int pending, on;
    pthread_mutex_t lock;
} Cad;

static inline CadModel *cad_model_alloc(int Mmax) {
    CadModel *m = (CadModel *)calloc(1, sizeof(CadModel));
    m->K = (float *)calloc((size_t)Mmax * CAD_DMAX, 4);
    m->V = (float *)calloc((size_t)Mmax * CAD_NOUT, 4);
    m->dens = (float *)calloc((size_t)Mmax, 4);
    return m;
}
static inline void cad_model_free(CadModel *m) { if (m) { free(m->K); free(m->V); free(m->dens); free(m); } }

/* encoder for LANES queries: X (CAD_NIN, LANES) raw features -> Q (d, LANES) */
VI void cad_encode(const CadModel *m, float X[CAD_NIN][LANES], float Q[CAD_DMAX][LANES]) {
    float Hd[CAD_HMAX][LANES];
    for (int i = 0; i < CAD_NIN; i++) {
        const float xm = m->xm[i], xs = m->xs[i];
#pragma omp simd
        for (int l = 0; l < LANES; l++) X[i][l] = (X[i][l] - xm) / xs;
    }
    for (int j = 0; j < m->h; j++) {
        float a[LANES];
        const float *w = m->W1 + j * CAD_NIN;
#pragma omp simd
        for (int l = 0; l < LANES; l++) a[l] = 0.0f;
        for (int i = 0; i < CAD_NIN; i++) {
            const float wi = w[i];
#pragma omp simd
            for (int l = 0; l < LANES; l++) a[l] += wi * X[i][l];
        }
        const float b = m->b1[j];
#pragma omp simd
        for (int l = 0; l < LANES; l++) { float v = a[l] + b; Hd[j][l] = v > 0.0f ? v : 0.0f; }
    }
    for (int k = 0; k < m->d; k++) {
        float a[LANES];
        const float *w = m->W2 + k * CAD_HMAX;
#pragma omp simd
        for (int l = 0; l < LANES; l++) a[l] = 0.0f;
        for (int j = 0; j < m->h; j++) {
            const float wj = w[j];
#pragma omp simd
            for (int l = 0; l < LANES; l++) a[l] += wj * Hd[j][l];
        }
        const float b = m->b2[k];
#pragma omp simd
        for (int l = 0; l < LANES; l++) Q[k][l] = a[l] + b;
    }
}

/* correction (5, LANES) in physical units for LANES raw feature vectors X (CAD_NIN, LANES); X is overwritten */
VI void cad_predict_lanes(const CadModel *m, float X[CAD_NIN][LANES], float C[CAD_NOUT][LANES]) {
    float Q[CAD_DMAX][LANES];
    cad_encode(m, X, Q);
    float sw[LANES], sv[CAD_NOUT][LANES];
#pragma omp simd
    for (int l = 0; l < LANES; l++) { sw[l] = 0.0f; for (int o = 0; o < CAD_NOUT; o++) sv[o][l] = 0.0f; }
    const float invT = 1.0f / m->T;
    for (int mm = 0; mm < m->M; mm++) {
        const float *k = m->K + (size_t)mm * CAD_D;
        const float v0 = m->V[mm * 5] - m->vshift[0], v1 = m->V[mm * 5 + 1] - m->vshift[1], v2 = m->V[mm * 5 + 2] - m->vshift[2],
                    v3 = m->V[mm * 5 + 3] - m->vshift[3], v4 = m->V[mm * 5 + 4] - m->vshift[4];
        const float dn = m->dens[mm];
        float d2[LANES];
#pragma omp simd
        for (int l = 0; l < LANES; l++) d2[l] = 0.0f;
#pragma GCC unroll 20
        for (int i = 0; i < CAD_D; i++) {
            const float ki = k[i];
#pragma omp simd
            for (int l = 0; l < LANES; l++) { float e = Q[i][l] - ki; d2[l] += e * e; }
        }
#pragma omp simd
        for (int l = 0; l < LANES; l++) {
            float a = -sqrtf(d2[l]) * invT;
            float kern = a < -87.0f ? 0.0f : v_exp(a);
            float w = kern / dn;
            sw[l] += w;
            sv[0][l] += w * v0; sv[1][l] += w * v1; sv[2][l] += w * v2; sv[3][l] += w * v3; sv[4][l] += w * v4;
        }
    }
#pragma omp simd
    for (int l = 0; l < LANES; l++) {
        float den = sw[l] > 1.0e-12f ? sw[l] : 1.0e-12f;
        for (int o = 0; o < CAD_NOUT; o++) C[o][l] = (sv[o][l] / den + m->vshift[o]) * m->ys[o] + m->ym[o];
    }
}

/* feature row of one state (10-vector layout of race/state.py) and the command applied during its step */
#define CAD_FEAT(X, base, S, l, u0, u1) do { \
        X[(base) + 0][l] = S[0][l]; X[(base) + 1][l] = S[1][l]; X[(base) + 2][l] = S[2][l]; X[(base) + 3][l] = S[9][l]; \
        X[(base) + 4][l] = (u0); X[(base) + 5][l] = (u1); } while (0)

/* add the correction after the Pacejka step: S is the state after the step, th0 the heading before it */
VI void cad_apply_lane(float S[10][LANES], int l, const float C[CAD_NOUT][LANES], float th0) {
    sc_t r0 = v_sincos(th0);
    S[0][l] += C[0][l];
    S[1][l] += C[1][l];
    float th = v_wrap(S[3][l] + C[2][l]);
    sc_t r1 = v_sincos(th);
    S[3][l] = th; S[4][l] = r1.c; S[5][l] = r1.s;
    S[6][l] += r0.c * C[3][l] - r0.s * C[4][l];
    S[7][l] += r0.s * C[3][l] + r0.c * C[4][l];
}
#endif
