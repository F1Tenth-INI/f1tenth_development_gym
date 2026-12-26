/* Residual of the Pacejka model in the MPPI rollouts: CAD or MLP, and the network that corrects the start state.
 *
 * The same computation as residual_model.py (which trains it), for LANES rollouts at once:
 *   x    = [r, v_x, v_y, delta, steer, accel] of the states t-2, t-1, t (oldest first), commands = the ones applied
 *          during those steps;  xn = (x - xm) / xs
 *   MLP  = net(xn) * ys
 *   CAD:   q = net(xn),  k_m = exp(-|q - K_m| / T),  w_m = k_m / dens_m,
 *          (sum_m w_m (V_m - c) / max(sum_m w_m, 1e-12) + c) * ys,   c = plain mean of the stored V
 *   correction [yaw rate, v_x, heading, body-frame dx, dy, v_y], added after the Pacejka step.
 *   start: o = omax tanh(offset_net(xn) / omax) * noise, added to the last three states before the rollouts
 * K (embedded memory), V (its normalized residuals) and dens (density of each key) are computed by the trainer.
 * exp is the vectorized Cephes exp of vecmath.h; arguments below -87 give 0.
 */
#ifndef RESIDUAL_H
#define RESIDUAL_H
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include "vecmath.h"

#define RES_NIN 18
#define RES_NOUT 6
#define RES_WMAX 256     /* widest layer */
#define RES_LMAX 6       /* most linear layers */
#define CAD_D 20         /* embedding dimension, fixed at compile time (the loops vectorize) */
#define OFF_HMAX 64

typedef struct { int nl, size[RES_LMAX + 1]; float *W[RES_LMAX], *b[RES_LMAX]; } Net;   /* linear layers with ReLU between them */

typedef struct {
    int cad, M;          /* cad: 1 CAD, 0 MLP; M memory entries (CAD) */
    float T;
    Net net, off;        /* off.nl = 0: no offset network */
    float omax, noise[RES_NOUT];
    float xm[RES_NIN], xs[RES_NIN], ys[RES_NOUT];
    float *K;            /* (M, CAD_D) */
    float *V;            /* (M, 6) normalized residuals */
    float *dens;         /* (M,) */
    float vshift[RES_NOUT];   /* plain mean of V */
} ResModel;

typedef struct {
    ResModel *live, *next;
    int pending, on;
    pthread_mutex_t lock;
} Residual;

static inline ResModel *res_model_alloc(int Mmax) {
    ResModel *m = (ResModel *)calloc(1, sizeof(ResModel));
    m->K = (float *)calloc((size_t)Mmax * CAD_D + 1, 4);
    m->V = (float *)calloc((size_t)Mmax * RES_NOUT + 1, 4);
    m->dens = (float *)calloc((size_t)Mmax + 1, 4);
    return m;
}
static inline void net_free(Net *n) { for (int i = 0; i < RES_LMAX; i++) { free(n->W[i]); free(n->b[i]); n->W[i] = n->b[i] = NULL; } n->nl = 0; }
static inline void res_model_free(ResModel *m) { if (m) { net_free(&m->net); net_free(&m->off); free(m->K); free(m->V); free(m->dens); free(m); } }
/* weights: for every layer W (out, in) then b (out), one after the other. Returns the number of floats read, -1 if too large */
static inline int net_set(Net *n, int nl, const int *size, const float *w) {
    if (nl > RES_LMAX) return -1;
    for (int i = 0; i <= nl; i++) if (size[i] > RES_WMAX) return -1;
    net_free(n);
    n->nl = nl;
    int p = 0;
    for (int i = 0; i <= nl; i++) n->size[i] = size[i];
    for (int i = 0; i < nl; i++) {
        size_t a = (size_t)size[i] * size[i + 1];
        n->W[i] = (float *)malloc(a * 4); memcpy(n->W[i], w + p, a * 4); p += (int)a;
        n->b[i] = (float *)malloc((size_t)size[i + 1] * 4); memcpy(n->b[i], w + p, (size_t)size[i + 1] * 4); p += size[i + 1];
    }
    return p;
}

/* X (size[0], LANES) -> Y (size[nl], LANES) */
VI void net_forward(const Net *n, const float X[][LANES], float Y[][LANES]) {
    float A[2][RES_WMAX][LANES] __attribute__((aligned(64)));
    const float (*in)[LANES] = X;
    for (int i = 0; i < n->nl; i++) {
        const int ni = n->size[i], no = n->size[i + 1], last = i == n->nl - 1;
        float (*out)[LANES] = last ? Y : A[i & 1];
        for (int j = 0; j < no; j++) {
            float a[LANES];
            const float *w = n->W[i] + (size_t)j * ni;
            const float b = n->b[i][j];
#pragma omp simd
            for (int l = 0; l < LANES; l++) a[l] = 0.0f;
            for (int k = 0; k < ni; k++) {
                const float wk = w[k];
#pragma omp simd
                for (int l = 0; l < LANES; l++) a[l] += wk * in[k][l];
            }
#pragma omp simd
            for (int l = 0; l < LANES; l++) { float v = a[l] + b; out[j][l] = (last || v > 0.0f) ? v : 0.0f; }
        }
        in = (const float (*)[LANES])out;
    }
}

VI void res_normalize(const ResModel *m, float X[RES_NIN][LANES]) {
    for (int i = 0; i < RES_NIN; i++) {
        const float xm = m->xm[i], xs = m->xs[i];
#pragma omp simd
        for (int l = 0; l < LANES; l++) X[i][l] = (X[i][l] - xm) / xs;
    }
}

/* correction (6, LANES) in physical units for LANES raw input vectors X (18, LANES); X is overwritten */
VI void res_predict_lanes(const ResModel *m, float X[RES_NIN][LANES], float C[RES_NOUT][LANES]) {
    res_normalize(m, X);
    if (!m->cad) {
        net_forward(&m->net, (const float (*)[LANES])X, C);
        for (int o = 0; o < RES_NOUT; o++) for (int l = 0; l < LANES; l++) C[o][l] *= m->ys[o];
        return;
    }
    float Q[CAD_D][LANES];
    net_forward(&m->net, (const float (*)[LANES])X, Q);
    float sw[LANES], sv[RES_NOUT][LANES];
#pragma omp simd
    for (int l = 0; l < LANES; l++) { sw[l] = 0.0f; for (int o = 0; o < RES_NOUT; o++) sv[o][l] = 0.0f; }
    const float invT = 1.0f / m->T;
    for (int mm = 0; mm < m->M; mm++) {
        const float *k = m->K + (size_t)mm * CAD_D, *v = m->V + (size_t)mm * RES_NOUT;
        const float v0 = v[0] - m->vshift[0], v1 = v[1] - m->vshift[1], v2 = v[2] - m->vshift[2],
                    v3 = v[3] - m->vshift[3], v4 = v[4] - m->vshift[4], v5 = v[5] - m->vshift[5];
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
            sv[0][l] += w * v0; sv[1][l] += w * v1; sv[2][l] += w * v2;
            sv[3][l] += w * v3; sv[4][l] += w * v4; sv[5][l] += w * v5;
        }
    }
#pragma omp simd
    for (int l = 0; l < LANES; l++) {
        float den = sw[l] > 1.0e-12f ? sw[l] : 1.0e-12f;
        for (int o = 0; o < RES_NOUT; o++) C[o][l] = (sv[o][l] / den + m->vshift[o]) * m->ys[o];
    }
}

/* input row of one state (10-vector) and the command applied during its step */
#define RES_FEAT(X, base, S, l, u0, u1) do { \
        X[(base) + 0][l] = S[0][l]; X[(base) + 1][l] = S[1][l]; X[(base) + 2][l] = S[2][l]; X[(base) + 3][l] = S[9][l]; \
        X[(base) + 4][l] = (u0); X[(base) + 5][l] = (u1); } while (0)

/* add the correction after the Pacejka step: S is the state after the step, th0 the heading before it */
VI void res_apply_lane(float S[10][LANES], int l, const float C[RES_NOUT][LANES], float th0) {
    sc_t r0 = v_sincos(th0);
    S[0][l] += C[0][l];
    S[1][l] += C[1][l];
    S[2][l] += C[5][l];
    float th = v_wrap(S[3][l] + C[2][l]);
    sc_t r1 = v_sincos(th);
    S[3][l] = th; S[4][l] = r1.c; S[5][l] = r1.s;
    S[6][l] += r0.c * C[3][l] - r0.s * C[4][l];
    S[7][l] += r0.s * C[3][l] + r0.c * C[4][l];
}

/* the last three states h (3, 10) moved by the offset network; u (3, 2) the commands applied during their steps */
static inline void res_correct_start(const ResModel *m, float h[3][10], const float u[3][2]) {
    if (!m->off.nl) return;
    float X[RES_NIN][LANES], O[RES_WMAX][LANES], d[RES_NOUT];
    for (int l = 0; l < LANES; l++) for (int j = 0; j < 3; j++) {
        const float x[6] = {h[j][0], h[j][1], h[j][2], h[j][9], u[j][0], u[j][1]};
        for (int i = 0; i < 6; i++) X[6 * j + i][l] = x[i];
    }
    res_normalize(m, X);
    net_forward(&m->off, (const float (*)[LANES])X, O);
    for (int o = 0; o < RES_NOUT; o++) d[o] = m->omax * tanhf(O[o][0] / m->omax) * m->noise[o];
    const float c = cosf(h[2][3]), s = sinf(h[2][3]);
    const float dx = c * d[4] - s * d[5], dy = s * d[4] + c * d[5];
    for (int j = 0; j < 3; j++) {
        h[j][0] += d[0]; h[j][1] += d[1]; h[j][2] += d[2]; h[j][3] += d[3];
        h[j][4] = cosf(h[j][3]); h[j][5] = sinf(h[j][3]);
        h[j][6] += dx; h[j][7] += dy;
    }
}
#endif
