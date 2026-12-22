// The MPPI step per sample, shared by the backends (SYCL work-item, CPU thread).
#pragma once

#include <cstddef>
#include <cstdint>

#include "cost.hpp"
#include "residual.hpp"
#include "rng.hpp"

namespace mppi {

struct PlannerConfig {
    int batch_size = 512;
    int horizon = 35;
    int intermediate_steps = 2;
    int delay_steps = 0;
    int max_waypoints = 64;
    int n_render = 20;          // rollouts copied back for rendering
    float dt = 0.04f;
    float noise_std[NU] = {0.1f, 0.6f};
    // Smooth sampling noise: independent normal values only every noise_knot_spacing steps of the free part of the
    // horizon, linearly interpolated in between. 1: independent noise at every step (white, as mppi-lite-jax).
    int noise_knot_spacing = 1;
    float control_min[NU] = {-1.f, -1.f};
    float control_max[NU] = {1.f, 1.f};
    bool motor_pid = false;
    uint64_t seed = 0;
};

// Everything one control step reads. Plain values and pointers, so it can be copied into a SYCL kernel.
struct StepArgs {
    PlannerConfig config;
    CarParams car;
    CostWeights weights;
    WallMap wall_map;
    const float* state;          // (NX)
    const float* sent_controls;  // (delay_steps, NU), already in the delay buffer
    const float* waypoints;      // (n_waypoints, NWP)
    int n_waypoints;
    const float* last_plan;      // (horizon, NU), warm start
    const float* noise;          // optional (batch, horizon, NU), replaces the RNG (tests)
    uint64_t key;                // RNG key of this step
    // cpu backend only
    const ResidualNet* residual = nullptr;  // learned correction of the car model, null: none
    const float* history = nullptr;         // (2, RES_NF) residual features of the two steps before state
    float speed_limit = 1e9f;               // [m/s] costs SPEED_LIMIT_WEIGHT * (v_x - speed_limit)^2 per step above it
    float uncertainty_weight = 0.f;         // cost per step and unit of uncertainty of the residual above 1
};

constexpr float SPEED_LIMIT_WEIGHT = 20.f;

inline void init_window(const StepArgs& a, float* window) {
    if (a.residual)
        for (int i = 0; i < 2 * RES_NF; ++i) window[RES_NF + i] = a.history[i];
}

// Sampling noise of sample b at knot time t (scaled by noise_std)
inline void knot_noise(int b, int t, const StepArgs& a, float n[NU]) {
    normal2(uint32_t(b), uint32_t(t), a.key, n[0], n[1]);
    n[0] *= a.config.noise_std[0];
    n[1] *= a.config.noise_std[1];
}

// Samples the controls of sample b around the shifted last plan, rolls the car out and returns the total cost.
// Writes the controls to q (horizon, NU) and, if not null, the states to rollout (horizon, NX).
inline float rollout_sample(int b, const StepArgs& a, float* q, float* rollout) {
    const PlannerConfig& c = a.config;
    const int H = c.horizon, D = c.delay_steps;
    float s[NX];
    for (int i = 0; i < NX; ++i) s[i] = a.state[i];
    float window[RES_NIN];
    init_window(a, window);
    float u[NU], u_prev[NU] = {0.f, 0.f};
    float total = 0.f;
    const int L = c.noise_knot_spacing > 1 ? c.noise_knot_spacing : 1;
    int knot = -1;                        // knot before the current step (smooth noise)
    float lo[NU] = {0.f, 0.f}, hi[NU] = {0.f, 0.f};  // noise at that knot and the next
    for (int t = 0; t < H; ++t) {
        if (t < D) {
            u[0] = a.sent_controls[t * NU];
            u[1] = a.sent_controls[t * NU + 1];
        } else {
            // Warm start: the last plan shifted by one step, its last control repeated
            const int src = t + 1 < H ? t + 1 : H - 1;
            float n0 = 0.f, n1 = 0.f;
            if (b > 0) {  // sample 0 re-evaluates the shifted last plan
                if (a.noise) {
                    n0 = a.noise[(size_t(b) * H + t) * NU];
                    n1 = a.noise[(size_t(b) * H + t) * NU + 1];
                } else if (L == 1) {
                    float n[NU];
                    knot_noise(b, t, a, n);
                    n0 = n[0];
                    n1 = n[1];
                } else {
                    // Knots at t = D, D + L, D + 2L, ...: the first free control is a knot
                    const int k = (t - D) / L;
                    if (k != knot) {
                        knot = k;
                        knot_noise(b, D + k * L, a, lo);
                        knot_noise(b, D + (k + 1) * L, a, hi);
                    }
                    const float f = float(t - D - k * L) / float(L);
                    n0 = lo[0] + f * (hi[0] - lo[0]);
                    n1 = lo[1] + f * (hi[1] - lo[1]);
                }
            }
            u[0] = clip(a.last_plan[src * NU] + n0, c.control_min[0], c.control_max[0]);
            u[1] = clip(a.last_plan[src * NU + 1] + n1, c.control_min[1], c.control_max[1]);
        }
        q[t * NU] = u[0];
        q[t * NU + 1] = u[1];

        float excess = 0.f;
        residual_car_step(s, u, window, a.residual, a.car, c.dt, c.intermediate_steps, c.motor_pid,
                          a.uncertainty_weight > 0.f ? &excess : nullptr);
        total += a.uncertainty_weight * excess;
        if (s[LINEAR_VEL_X] > a.speed_limit) total += SPEED_LIMIT_WEIGHT * sq(s[LINEAR_VEL_X] - a.speed_limit);
        total += stage_cost(s, u, a.waypoints, a.n_waypoints, a.weights, a.wall_map);
        if (t > 0) total += smoothness_cost(u, u_prev, a.weights);
        if (t == H - 1) total += terminal_cost(s, a.waypoints, a.n_waypoints, a.weights);
        u_prev[0] = u[0];
        u_prev[1] = u[1];
        if (rollout)
            for (int i = 0; i < NX; ++i) rollout[t * NX + i] = s[i];
    }
    return total;
}

// States after each control of plan (horizon, NU), written to trajectory (horizon, NX)
inline void plan_trajectory(const StepArgs& a, const float* plan, float* trajectory) {
    float s[NX];
    for (int i = 0; i < NX; ++i) s[i] = a.state[i];
    float window[RES_NIN];
    init_window(a, window);
    for (int t = 0; t < a.config.horizon; ++t) {
        residual_car_step(s, plan + t * NU, window, a.residual, a.car, a.config.dt, a.config.intermediate_steps, a.config.motor_pid);
        for (int i = 0; i < NX; ++i) trajectory[t * NX + i] = s[i];
    }
}

inline uint64_t step_key(uint64_t seed, uint64_t step) { return seed * 0x9E3779B97F4A7C15ull + step; }

}  // namespace mppi
