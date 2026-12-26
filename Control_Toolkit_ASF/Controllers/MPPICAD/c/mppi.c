/* MPPI in C: mppi-lite-jax (MPPILite/mppi_lite_jax_planner.py: process_observation_jax, the cost function of
 * shared_cost_jax.py and the Pacejka model of car_model_jax.py), vectorized over rollouts; residual (CAD or MLP): residual.h.
 *
 * The sampling noise is either passed in (the JAX normals of mppi.py, for the equivalence check) or drawn here
 * with a counter-based hash and Box-Muller (fast; same distribution, other numbers).
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "vecmath.h"
#include "residual.h"

#define D_STATE 10
#define HMAX 64
#define NWP 30
/* waypoint table columns (race/track.py) */
#define W_X 1
#define W_Y 2
#define W_PSI 3
#define W_VX 5
#define W_DR 8
#define W_DL 9

enum { C_LATERAL, C_HEADING, C_SPEED, C_SPEED_FACTOR, C_PROGRESS, C_BORDER, C_BORDER_MARGIN, C_WALL, C_WALL_MARGIN,
       C_CRASH, C_CRASH_MARGIN, C_ANGULAR, C_TRANSLATIONAL, C_ANG_SMOOTH, C_TRANS_SMOOTH, C_T_LATERAL, C_T_HEADING,
       C_T_SPEED, C_T_SPEED_FACTOR, C_T_HEADING_BOUND, C_T_MAX_HEADING, C_TEMPERATURE, C_N };

typedef struct {
    int B, H, d, nsub, threads, gw, gh, ndisplay;
    float dt_sub, noise_std[2], lo[2], hi[2];
    float cp[32];
    float w[C_N];
    const float *grid; /* (gh, gw) wall distance */
    float ox, oy, oc, os, res, corner[4][2];
    float *last_q, *sent; /* (H, 2), (d, 2) */
    float *q;            /* (B, H, 2) sampled sequences */
    float *cost;         /* (B,) */
    float *display;      /* (ndisplay, H, 10) first rollouts, for the viewer */
    float *optimal;      /* (H, 10) */
    uint32_t seed, counter;
    Residual residual;      /* residual of Pacejka (residual.h); off until the trainer publishes a model */
    int res_mmax;
    float hist_s[2][D_STATE], hist_u[2][2];   /* observed states t-2, t-1 and the commands applied during them */
} Mppi;

/* the residual model to use in this step, or NULL (off / not trained yet) */
static inline const ResModel *res_current(Mppi *c) {
    if (!c->residual.live) return NULL;
    pthread_mutex_lock(&c->residual.lock);
    if (c->residual.pending) { ResModel *t = c->residual.live; c->residual.live = c->residual.next; c->residual.next = t; c->residual.pending = 0; }
    pthread_mutex_unlock(&c->residual.lock);
    return (c->residual.on && c->residual.live->net.nl > 0 && (!c->residual.live->cad || c->residual.live->M > 0)) ? c->residual.live : NULL;
}

/* one Euler step of the pure Pacejka model (car_dynamics, ODE:pacejka) for LANES states in place */
VI void pacejka_lane(float S[D_STATE][LANES], int l, float u_steer, float u_acc, const float *cp, float dt) {
    const float mu = cp[P_MU], lf = cp[P_LF], lr = cp[P_LR], h_cg = cp[P_H], m = cp[P_M], I_z = cp[P_IZ], g_ = cp[P_G];
    const float s_min = cp[P_SMIN], s_max = cp[P_SMAX], sv_min = cp[P_SVMIN], sv_max = cp[P_SVMAX], v_dead = cp[P_VDEAD];
    float psi_dot = S[0][l], v_x = S[1][l], v_y = S[2][l], psi = S[3][l], s_x = S[6][l], s_y = S[7][l], delta = S[9][l];
    float diff = u_steer * cp[P_STEERM] - delta;
    float delta_dot = (fabsf(diff) > cp[P_SDL] ? 1.0f : 0.0f) * (diff * cp[P_SERVO]);
    delta_dot = v_clip(delta_dot, sv_min, sv_max);
    int at_min = (delta <= s_min) & (delta_dot <= 0.0f), at_max = (delta >= s_max) & (delta_dot >= 0.0f);
    delta_dot = delta_dot * ((at_min | at_max) ? 0.0f : 1.0f);
    delta_dot = v_clip(delta_dot, sv_min, sv_max);
    float t = v_tanh(25.0f * u_acc);
    float sig_neg = 0.5f * (1.0f - t), sig_pos = 0.5f * (1.0f + t);
    float neutral = v_max(0.0f, 1.0f - sig_neg - sig_pos);
    float vxd = u_acc * (sig_neg * cp[P_BRAKE] + sig_pos * cp[P_ACCEL] + neutral);
    float vel = v_x == 0.0f ? 1.0e-4f : v_x;
    float pos_limit = vel > cp[P_VSW] ? cp[P_AMAX] * cp[P_VSW] / vel : cp[P_AMAX];
    int low = (v_x < cp[P_VMIN]) & (vxd < 0.0f), high = (v_x > cp[P_VMAX]) & (vxd > 0.0f);
    vxd = (low | high) ? 0.0f : vxd;
    vxd = v_clip(vxd, cp[P_AMIN], pos_limit);
    float mf = mu * g_;
    vxd = v_clip(vxd, -mf, mf);
    float ssign = v_x / sqrtf(v_x * v_x + v_dead * v_dead);
    vxd = vxd + (-cp[P_CRR] * g_ * ssign);
    vxd = v_clip(vxd, -mf, mf);
    float vxs = v_max(fabsf(v_x), 1.0e-3f);
    float sgn = v_x > 0.0f ? 1.0f : (v_x < 0.0f ? -1.0f : 0.0f);
    float alpha_f = -v_atan((v_y + psi_dot * lf) / vxs) + sgn * delta;
    float alpha_r = -v_atan((v_y - psi_dot * lr) / vxs);
    float F_zf = m * (-vxd * h_cg + g_ * lr) / (lr + lf);
    float F_zr = m * (vxd * h_cg + g_ * lf) / (lr + lf);
    float bf = cp[P_BF] * alpha_f, br = cp[P_BR] * alpha_r;
    float F_yf = mu * F_zf * cp[P_DF] * v_sin(cp[P_CF] * v_atan(bf - cp[P_EF] * (bf - v_atan(bf))));
    float F_yr = mu * F_zr * cp[P_DR] * v_sin(cp[P_CR] * v_atan(br - cp[P_ER] * (br - v_atan(br))));
    float q = vxd / (mu * g_);
    float lat = sqrtf(v_max(1.0f - q * q, 1.0e-4f));
    F_yf = F_yf * lat; F_yr = F_yr * lat;
    float v2 = vxd + (-cp[P_CURVE] * sqrtf(F_yf * F_yf + F_yr * F_yr) / m * ssign);
    v2 = v_clip(v2, -mf, mf);
    sc_t a1 = v_sincos(psi), a2 = v_sincos(delta);
    float d_s_x = v_x * a1.c - v_y * a1.s, d_s_y = v_x * a1.s + v_y * a1.c;
    float d_v_x = v2 - F_yf * a2.s / m + v_y * psi_dot;
    float d_v_y = (F_yr + F_yf * a2.c) / m - v_x * psi_dot;
    float d_pd = (-lr * F_yr + lf * F_yf * a2.c) / I_z;
    float n_vx = v_x + dt * d_v_x, n_vy = v_y + dt * d_v_y;
    float n_psi = v_wrap(psi + dt * psi_dot);
    float vxo = n_vx < 1.0e-3f ? 1.0e-3f : n_vx;
    sc_t a3 = v_sincos(n_psi);
    S[0][l] = psi_dot + dt * d_pd;
    S[1][l] = n_vx;
    S[2][l] = n_vy;
    S[3][l] = n_psi;
    S[4][l] = a3.c;
    S[5][l] = a3.s;
    S[6][l] = s_x + dt * d_s_x;
    S[7][l] = s_y + dt * d_s_y;
    S[8][l] = v_atan(n_vy / vxo);
    S[9][l] = v_clip(delta + dt * delta_dot, s_min, s_max);
}

/* wall_distance: closest body corner to a wall, bilinear between cell centres; off the map 0 */
VI float wall_dist_lane(const Mppi *c, float X, float Y, float th) {
    sc_t r = v_sincos(th);
    float best = INFINITY;
    for (int k = 0; k < 4; k++) {
        float x = X + r.c * c->corner[k][0] - r.s * c->corner[k][1] - c->ox;
        float y = Y + r.s * c->corner[k][0] + r.c * c->corner[k][1] - c->oy;
        float u = (x * c->oc + y * c->os) / c->res - 0.5f;
        float v = (-x * c->os + y * c->oc) / c->res - 0.5f;
        int inside = (u >= -0.5f) & (u < (float)c->gw - 0.5f) & (v >= -0.5f) & (v < (float)c->gh - 0.5f);
        float fu0 = floorf(u), fv0 = floorf(v);
        fu0 = v_clip(fu0, -2.0f, (float)c->gw + 1.0f); fv0 = v_clip(fv0, -2.0f, (float)c->gh + 1.0f);
        int col = (int)fu0, row = (int)fv0;
        float fu = u - (float)col, fv = v - (float)row;
        int r0 = row < 0 ? 0 : (row > c->gh - 1 ? c->gh - 1 : row), r1 = row + 1 < 0 ? 0 : (row + 1 > c->gh - 1 ? c->gh - 1 : row + 1);
        int c0 = col < 0 ? 0 : (col > c->gw - 1 ? c->gw - 1 : col), c1 = col + 1 < 0 ? 0 : (col + 1 > c->gw - 1 ? c->gw - 1 : col + 1);
        float g00 = c->grid[r0 * c->gw + c0], g01 = c->grid[r0 * c->gw + c1], g10 = c->grid[r1 * c->gw + c0], g11 = c->grid[r1 * c->gw + c1];
        float dd = (1.0f - fv) * ((1.0f - fu) * g00 + fu * g01) + fv * ((1.0f - fu) * g10 + fu * g11);
        float val = inside ? dd : 0.0f;
        best = val < best ? val : best;
    }
    return best;
}

static void rollout_cost_chunk(Mppi *c, int b0, int nb, const float *state, const float hist[2][D_STATE], const float *wps, const ResModel *cm) {
    const int H = c->H;
    float S[D_STATE][LANES], cost[LANES], u0[LANES], u1[LANES], p0[LANES], p1[LANES];
    float P2[D_STATE][LANES], P1[D_STATE][LANES], S0[D_STATE][LANES], U2[2][LANES], U1[2][LANES];
    const float *w = c->w;
    for (int l = 0; l < LANES; l++) { for (int i = 0; i < D_STATE; i++) S[i][l] = state[i]; cost[l] = 0.0f; }
    for (int l = 0; l < LANES; l++) {
        for (int i = 0; i < D_STATE; i++) { P2[i][l] = hist[0][i]; P1[i][l] = hist[1][i]; }
        U2[0][l] = c->hist_u[0][0]; U2[1][l] = c->hist_u[0][1]; U1[0][l] = c->hist_u[1][0]; U1[1][l] = c->hist_u[1][1];
    }
    for (int t = 0; t < H; t++) {
        for (int l = 0; l < LANES; l++) {
            int b = b0 + (l < nb ? l : nb - 1);
            const float *q = c->q + ((size_t)b * H + t) * 2;
            u0[l] = q[0]; u1[l] = q[1];
            if (t > 0) { p0[l] = q[-2]; p1[l] = q[-1]; }
        }
        float CC[RES_NOUT][LANES];
        if (cm) {
            float X[RES_NIN][LANES];
            for (int l = 0; l < LANES; l++) {
                RES_FEAT(X, 0, P2, l, U2[0][l], U2[1][l]);
                RES_FEAT(X, 6, P1, l, U1[0][l], U1[1][l]);
                RES_FEAT(X, 12, S, l, u0[l], u1[l]);
                for (int i = 0; i < D_STATE; i++) S0[i][l] = S[i][l];
            }
            res_predict_lanes(cm, X, CC);
        }
        for (int s = 0; s < c->nsub; s++) {
#pragma omp simd
            for (int l = 0; l < LANES; l++) pacejka_lane(S, l, u0[l], u1[l], c->cp, c->dt_sub);
        }
        if (cm) {
            for (int l = 0; l < LANES; l++) {
                res_apply_lane(S, l, CC, S0[3][l]);
                for (int i = 0; i < D_STATE; i++) { P2[i][l] = P1[i][l]; P1[i][l] = S0[i][l]; }
                U2[0][l] = U1[0][l]; U2[1][l] = U1[1][l]; U1[0][l] = u0[l]; U1[1][l] = u1[l];
            }
        }
        /* nearest of the next waypoints */
        float best[LANES]; int bi[LANES];
        for (int l = 0; l < LANES; l++) { best[l] = INFINITY; bi[l] = 0; }
        for (int j = 0; j < NWP; j++) {
            const float wx = wps[j * 10 + W_X], wy = wps[j * 10 + W_Y];
#pragma omp simd
            for (int l = 0; l < LANES; l++) {
                float dx = S[6][l] - wx, dy = S[7][l] - wy;
                float d2 = dx * dx + dy * dy;
                int better = d2 < best[l];
                best[l] = better ? d2 : best[l];
                bi[l] = better ? j : bi[l];
            }
        }
#pragma omp simd
        for (int l = 0; l < LANES; l++) {
            const float *wp = wps + bi[l] * 10;
            float psi = wp[W_PSI];
            sc_t rp = v_sincos(psi);
            float dx = S[6][l] - wp[W_X], dy = S[7][l] - wp[W_Y];
            float lateral = -rp.s * dx + rp.c * dy;
            sc_t eh = v_sincos(S[3][l] - psi);
            float he = v_atan2(eh.s, eh.c);
            float edge = v_min(wp[W_DL] - lateral, wp[W_DR] + lateral);
            float bm = v_max(w[C_BORDER_MARGIN] - edge, 0.0f);
            float border = w[C_BORDER] * (bm * bm);
            float wd = wall_dist_lane(c, S[6][l], S[7][l], S[3][l]);
            float wm = v_max(w[C_WALL_MARGIN] - wd, 0.0f);
            float wall = w[C_WALL] * (wm * wm);
            float crash = w[C_CRASH] * (wd < w[C_CRASH_MARGIN] ? 1.0f : 0.0f);
            float v = S[1][l];
            float target = w[C_SPEED_FACTOR] * wp[W_VX];
            float sp = v - target;
            float speed = w[C_SPEED] * (sp * sp);
            float progress = -w[C_PROGRESS] * v * v_cos(he);
            float tracking = w[C_LATERAL] * (lateral * lateral) + w[C_HEADING] * (he * he);
            float control = w[C_ANGULAR] * fabsf(u0[l]) + w[C_TRANSLATIONAL] * fabsf(u1[l]);
            float ct = tracking + speed + progress + border + wall + crash + control;
            if (t > 0) {
                float d0 = u0[l] - p0[l], d1 = u1[l] - p1[l];
                ct = ct + (w[C_ANG_SMOOTH] * (d0 * d0) + w[C_TRANS_SMOOTH] * (d1 * d1));
            }
            if (t == H - 1) {
                float term = w[C_T_LATERAL] * (lateral * lateral) + w[C_T_HEADING] * (he * he);
                float hb = v_max(fabsf(he) - w[C_T_MAX_HEADING], 0.0f);
                term = term + w[C_T_HEADING_BOUND] * (hb * hb);
                float ts = v_max(v - w[C_T_SPEED_FACTOR] * wp[W_VX], 0.0f);
                term = term + w[C_T_SPEED] * (ts * ts);
                ct = ct + term;
            }
            cost[l] = cost[l] + ct;
        }
        for (int l = 0; l < nb; l++)
            if (b0 + l < c->ndisplay)
                for (int i = 0; i < D_STATE; i++) c->display[((size_t)(b0 + l) * H + t) * D_STATE + i] = S[i][l];
    }
    for (int l = 0; l < nb; l++) c->cost[b0 + l] = cost[l];
}

Mppi *mppi_create(const int *ints, const float *flt, const float *cp, const float *weights, const float *grid) {
    Mppi *c = (Mppi *)calloc(1, sizeof(Mppi));
    c->B = ints[0]; c->H = ints[1]; c->d = ints[2]; c->nsub = ints[3]; c->threads = ints[4] > 0 ? ints[4] : 1;
    c->gw = ints[5]; c->gh = ints[6]; c->ndisplay = ints[7]; c->seed = (uint32_t)ints[8];
    int i = 0;
    c->dt_sub = flt[i++]; c->noise_std[0] = flt[i++]; c->noise_std[1] = flt[i++];
    c->lo[0] = flt[i++]; c->lo[1] = flt[i++]; c->hi[0] = flt[i++]; c->hi[1] = flt[i++];
    c->ox = flt[i++]; c->oy = flt[i++]; c->oc = flt[i++]; c->os = flt[i++]; c->res = flt[i++];
    for (int k = 0; k < 4; k++) { c->corner[k][0] = flt[i++]; c->corner[k][1] = flt[i++]; }
    memcpy(c->cp, cp, sizeof c->cp);
    memcpy(c->w, weights, sizeof c->w);
    c->grid = grid;
    c->last_q = (float *)calloc((size_t)c->H * 2, 4);
    c->sent = (float *)calloc((size_t)(c->d > 0 ? c->d : 1) * 2, 4);
    c->q = (float *)calloc((size_t)c->B * c->H * 2, 4);
    c->cost = (float *)calloc(c->B, 4);
    c->display = (float *)calloc((size_t)(c->ndisplay > 0 ? c->ndisplay : 1) * c->H * D_STATE, 4);
    c->optimal = (float *)calloc((size_t)c->H * D_STATE, 4);
    return c;
}
void mppi_free(Mppi *c) {
    res_model_free(c->residual.live); res_model_free(c->residual.next); if (c->residual.live) pthread_mutex_destroy(&c->residual.lock);
    free(c->last_q); free(c->sent); free(c->q); free(c->cost); free(c->display); free(c->optimal); free(c);
}
void mppi_reset(Mppi *c) {
    memset(c->last_q, 0, (size_t)c->H * 2 * 4);
    memset(c->sent, 0, (size_t)(c->d > 0 ? c->d : 1) * 2 * 4);
}
const float *mppi_display(const Mppi *c) { return c->display; }
const float *mppi_optimal(const Mppi *c) { return c->optimal; }
const float *mppi_plan(const Mppi *c) { return c->last_q; }   /* (H, 2) weighted plan of the last step */

/* One step. noise (B, H, 2) standard normals, or NULL to draw them here. wps (30, 10). command[2]. */
void mppi_step(Mppi *c, const float *state, const float *wps, const float *noise_in, float *command) {
    const int B = c->B, H = c->H, d = c->d;
    float base[HMAX][2];
    for (int t = 0; t < H; t++) { int s = t + 1 < H ? t + 1 : H - 1; base[t][0] = c->last_q[s * 2]; base[t][1] = c->last_q[s * 2 + 1]; }
    float *noise = (float *)noise_in;
    float *own = NULL;
    if (!noise) { own = (float *)malloc(sizeof(float) * (size_t)B * H * 2 + 8); normal_noise(c->seed, c->counter++, own, B * H * 2); noise = own; }
    for (int b = 0; b < B; b++) {
        float *q = c->q + (size_t)b * H * 2;
        const float *e = noise + (size_t)b * H * 2;
#pragma omp simd
        for (int t = 0; t < H; t++) {
            float n0 = b == 0 ? 0.0f : e[t * 2] * c->noise_std[0], n1 = b == 0 ? 0.0f : e[t * 2 + 1] * c->noise_std[1];
            q[t * 2] = v_clip(base[t][0] + n0, c->lo[0], c->hi[0]);
            q[t * 2 + 1] = v_clip(base[t][1] + n1, c->lo[1], c->hi[1]);
        }
        for (int t = 0; t < d && t < H; t++) { q[t * 2] = c->sent[t * 2]; q[t * 2 + 1] = c->sent[t * 2 + 1]; }
    }
    free(own);
    const ResModel *cm = res_current(c);
    float start[3][D_STATE];                        /* last three states, corrected by the offset network */
    memcpy(start[0], c->hist_s, sizeof c->hist_s); memcpy(start[2], state, sizeof start[2]);
    if (cm) {                                       /* command acting now: first of the delay queue, without delay the warm start */
        const float u[3][2] = {{c->hist_u[0][0], c->hist_u[0][1]}, {c->hist_u[1][0], c->hist_u[1][1]},
                               {d > 0 ? c->sent[0] : base[0][0], d > 0 ? c->sent[1] : base[0][1]}};
        res_correct_start(cm, start, u);
    }
    state = start[2];
    int chunks = (B + LANES - 1) / LANES;
#pragma omp parallel for num_threads(c->threads) schedule(static) if (c->threads > 1 && chunks > 1)
    for (int k = 0; k < chunks; k++) {
        int b0 = k * LANES, nb = B - b0 < LANES ? B - b0 : LANES;
        rollout_cost_chunk(c, b0, nb, state, (const float (*)[D_STATE])start, (const float *)wps, cm);
    }
    float cmin = INFINITY;
    for (int b = 0; b < B; b++) cmin = c->cost[b] < cmin ? c->cost[b] : cmin;
    /* softmax(-(cost - min) / temperature); its maximum is 0 */
    float zs = 0.0f;
    float *wts = (float *)malloc(sizeof(float) * B);
    for (int b = 0; b < B; b++) { wts[b] = v_exp(-(c->cost[b] - cmin) / c->w[C_TEMPERATURE]); zs += wts[b]; }
    float seq[HMAX * 2];
    for (int i = 0; i < H * 2; i++) seq[i] = 0.0f;
    for (int b = 0; b < B; b++) {
        float wb = wts[b] / zs;
        const float *q = c->q + (size_t)b * H * 2;
#pragma omp simd
        for (int i = 0; i < H * 2; i++) seq[i] += q[i] * wb;
    }
    free(wts);
    /* optimal trajectory (display), as mppi_step returns it */
    {
        float S[D_STATE][LANES], P2[D_STATE][LANES], P1[D_STATE][LANES], S0[D_STATE][LANES], CC[RES_NOUT][LANES];
        float U2[2] = {c->hist_u[0][0], c->hist_u[0][1]}, U1[2] = {c->hist_u[1][0], c->hist_u[1][1]};
        for (int l = 0; l < LANES; l++) for (int i = 0; i < D_STATE; i++) {
            S[i][l] = state[i]; P2[i][l] = start[0][i]; P1[i][l] = start[1][i];
        }
        for (int t = 0; t < H; t++) {
            float a0 = seq[t * 2], a1 = seq[t * 2 + 1];
            if (cm) {
                float X[RES_NIN][LANES];
                for (int l = 0; l < LANES; l++) {
                    RES_FEAT(X, 0, P2, l, U2[0], U2[1]); RES_FEAT(X, 6, P1, l, U1[0], U1[1]); RES_FEAT(X, 12, S, l, a0, a1);
                    for (int i = 0; i < D_STATE; i++) S0[i][l] = S[i][l];
                }
                res_predict_lanes(cm, X, CC);
            }
            for (int s = 0; s < c->nsub; s++) pacejka_lane(S, 0, a0, a1, c->cp, c->dt_sub);
            if (cm) {
                res_apply_lane(S, 0, CC, S0[3][0]);
                for (int i = 0; i < D_STATE; i++) { P2[i][0] = P1[i][0]; P1[i][0] = S0[i][0]; }
                U2[0] = U1[0]; U2[1] = U1[1]; U1[0] = a0; U1[1] = a1;
            }
            for (int i = 0; i < D_STATE; i++) c->optimal[t * D_STATE + i] = S[i][0];
        }
    }
    int k = d < H ? d : H - 1;
    command[0] = seq[k * 2]; command[1] = seq[k * 2 + 1];
    if (d > 0) {
        for (int i = 0; i < d - 1; i++) { c->sent[i * 2] = c->sent[(i + 1) * 2]; c->sent[i * 2 + 1] = c->sent[(i + 1) * 2 + 1]; }
        c->sent[(d - 1) * 2] = seq[k * 2]; c->sent[(d - 1) * 2 + 1] = seq[k * 2 + 1];
    }
    memcpy(c->last_q, seq, (size_t)H * 2 * 4);
}

/* check.py, resync mode: the warm start and delay queue of the Python controller */
void mppi_test_sync(Mppi *c, const float *last_q, const float *sent) {
    memcpy(c->last_q, last_q, (size_t)c->H * 2 * 4);
    if (c->d > 0) memcpy(c->sent, sent, (size_t)c->d * 2 * 4);
}


/* ----------------------------------------------------------------------------------------------- residual API */
/* allocate the two model buffers (live / next) for at most mmax memory entries */
void mppi_res_init(Mppi *c, int mmax) {
    if (c->residual.live) return;
    c->res_mmax = mmax;
    c->residual.live = res_model_alloc(mmax); c->residual.next = res_model_alloc(mmax);
    pthread_mutex_init(&c->residual.lock, NULL);
}
void mppi_res_enable(Mppi *c, int on) { c->residual.on = on; }
/* publish a trained model (any thread); the next mppi_step uses it. ints: cad (1) or MLP (0), M, layers of the network, layers of the
 * offset network (0: none), then the layer sizes of both. scales: T, omax, noise[6], xm[18], xs[18], ys[6]. Returns 0, or -1 if it does
 * not fit. */
int mppi_res_publish(Mppi *c, const int *ints, const float *scales, const float *net, const float *off, const float *K,
                     const float *V, const float *dens) {
    const int cad = ints[0], M = cad ? ints[1] : 0, nl = ints[2], no = ints[3];
    if (!c->residual.live || M > c->res_mmax || nl < 1 || ints[4] != RES_NIN || ints[4 + nl] != (cad ? CAD_D : RES_NOUT)) return -1;
    if (no && (ints[5 + nl] != RES_NIN || ints[5 + nl + no] != RES_NOUT)) return -1;
    pthread_mutex_lock(&c->residual.lock);
    ResModel *m = c->residual.next;
    c->residual.pending = 0;
    if (net_set(&m->net, nl, ints + 4, net) < 0 || (no && net_set(&m->off, no, ints + 5 + nl, off) < 0)) {
        pthread_mutex_unlock(&c->residual.lock);
        return -1;
    }
    if (!no) net_free(&m->off);
    m->cad = cad; m->M = M;
    const float *p = scales;
    m->T = *p++; m->omax = *p++;
    memcpy(m->noise, p, sizeof m->noise); p += RES_NOUT;
    memcpy(m->xm, p, sizeof m->xm); p += RES_NIN;
    memcpy(m->xs, p, sizeof m->xs); p += RES_NIN;
    memcpy(m->ys, p, sizeof m->ys);
    if (M) { memcpy(m->K, K, (size_t)M * CAD_D * 4); memcpy(m->V, V, (size_t)M * RES_NOUT * 4); memcpy(m->dens, dens, (size_t)M * 4); }
    for (int o = 0; o < RES_NOUT; o++) {
        double acc = 0.0;
        for (int i = 0; i < M; i++) acc += V[(size_t)i * RES_NOUT + o];
        m->vshift[o] = M > 0 ? (float)(acc / M) : 0.0f;
    }
    c->residual.pending = 1;
    pthread_mutex_unlock(&c->residual.lock);
    return 0;
}
/* observed states t-2, t-1 (2, 10) and the commands applied during them (2, 2), before mppi_step */
void mppi_set_history(Mppi *c, const float *hs, const float *hu) {
    memcpy(c->hist_s, hs, sizeof c->hist_s); memcpy(c->hist_u, hu, sizeof c->hist_u);
}
/* one control step of the plain Pacejka model (the residual target of the trainer) */
void mppi_model_step(Mppi *c, const float *state, const float *u, float *out) {
    float S[D_STATE][LANES];
    for (int l = 0; l < LANES; l++) for (int i = 0; i < D_STATE; i++) S[i][l] = state[i];
    for (int s = 0; s < c->nsub; s++) pacejka_lane(S, 0, u[0], u[1], c->cp, c->dt_sub);
    for (int i = 0; i < D_STATE; i++) out[i] = S[i][0];
}
/* checks: corrections for N raw input rows X (N, 18) -> out (N, 6), with the current model */
int mppi_res_predict(Mppi *c, int N, const float *X, float *out) {
    const ResModel *cm = res_current(c);
    if (!cm) return -1;
    for (int b0 = 0; b0 < N; b0 += LANES) {
        float Xl[RES_NIN][LANES], C[RES_NOUT][LANES];
        for (int l = 0; l < LANES; l++) { int r = b0 + l < N ? b0 + l : N - 1; for (int i = 0; i < RES_NIN; i++) Xl[i][l] = X[(size_t)r * RES_NIN + i]; }
        res_predict_lanes(cm, Xl, C);
        for (int l = 0; l < LANES && b0 + l < N; l++) for (int o = 0; o < RES_NOUT; o++) out[(size_t)(b0 + l) * RES_NOUT + o] = C[o][l];
    }
    return 0;
}
/* checks: the rollouts of mppi_step for given control sequences q (B, H, 2) -> states (B, H, 10) */
void mppi_test_rollout(Mppi *c, const float *state, const float *wps, const float *q, float *out) {
    float *disp = c->display; int nd = c->ndisplay;
    memcpy(c->q, q, sizeof(float) * (size_t)c->B * c->H * 2);
    c->display = out; c->ndisplay = c->B;
    const ResModel *cm = res_current(c);
    float start[3][D_STATE];
    memcpy(start[0], c->hist_s, sizeof c->hist_s); memcpy(start[2], state, sizeof start[2]);
    if (cm) {
        const float u[3][2] = {{c->hist_u[0][0], c->hist_u[0][1]}, {c->hist_u[1][0], c->hist_u[1][1]}, {q[0], q[1]}};
        res_correct_start(cm, start, u);
    }
    for (int b0 = 0; b0 < c->B; b0 += LANES)
        rollout_cost_chunk(c, b0, c->B - b0 < LANES ? c->B - b0 : LANES, start[2], (const float (*)[D_STATE])start, wps, cm);
    c->display = disp; c->ndisplay = nd;
}
