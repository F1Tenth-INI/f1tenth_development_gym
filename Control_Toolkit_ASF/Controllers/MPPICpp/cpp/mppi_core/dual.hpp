// Dual-agent MPPI: one MPPI over the joint system of two cars (ego and opponent).
//
// Joint state = [ego state (NX), opponent state (NX)], joint control = [ego steer, ego accel, opp steer, opp accel].
// Each car has its own car model parameters, control limits, sampling noise, cost weights and body size (wall map
// corners). The sample cost is ego cost + opponent cost + a car-car collision cost, and one softmax over the joint
// samples gives both cars' plans. Car model, single-car costs and noise shape are the ones of mppi-cpp (mppi.hpp).
#pragma once

#include <cstddef>
#include <cstdint>

#include "cost.hpp"
#include "rng.hpp"

namespace mppi {

constexpr int N_CARS = 2;
constexpr int NX2 = N_CARS * NX;  // joint state size
constexpr int NU2 = N_CARS * NU;  // joint control size

// Weights of the joint problem: the car-car collision cost and the softmax temperature. Each body is approximated
// by N_BODY_CIRCLES circles along its length; the clearance is the smallest distance between the circle edges of the
// two cars (negative: overlap). Same shape as the wall terms of the single-car cost.
struct JointWeights {
    float car_proximity;     // car_proximity * relu(car_margin - clearance)^2
    float car_margin;        // m
    float car_crash;         // added at every step with clearance < car_crash_margin
    float car_crash_margin;  // m
    float temperature;       // softmax temperature of the joint cost (the per-car temperatures are not used)
};
constexpr int N_JOINT_WEIGHTS = sizeof(JointWeights) / sizeof(float);
static_assert(N_JOINT_WEIGHTS == 5, "update JOINT_WEIGHT_NAMES in mppi_dual_agent_planner.py");

constexpr int N_BODY_CIRCLES = 3;

enum Weighting { WEIGHTING_JOINT = 0, WEIGHTING_PER_CAR = 1 };

// Circles covering a car's rectangle (length x width): centres along the car's x axis, in the car frame
struct BodyCircles {
    float offset[N_BODY_CIRCLES];
    float radius;
};

inline BodyCircles make_body_circles(float length, float width) {
    BodyCircles c;
    const float seg = length / N_BODY_CIRCLES;  // each circle covers one segment of the length
    for (int k = 0; k < N_BODY_CIRCLES; ++k) c.offset[k] = -0.5f * length + (k + 0.5f) * seg;
    c.radius = std::sqrt(0.25f * seg * seg + 0.25f * width * width);  // through the segment's corners
    return c;
}

// Smallest distance between the bodies of two cars (circle edges), negative if they overlap
template <typename T>
inline T car_clearance(const T* s0, const T* s1, const BodyCircles& c0, const BodyCircles& c1) {
    using std::cos; using std::sin; using std::sqrt;
    const T cos0 = cos(s0[POSE_THETA]), sin0 = sin(s0[POSE_THETA]);
    const T cos1 = cos(s1[POSE_THETA]), sin1 = sin(s1[POSE_THETA]);
    T best_sq = T(0);
    for (int i = 0; i < N_BODY_CIRCLES; ++i) {
        const T x0 = s0[POSE_X] + cos0 * c0.offset[i], y0 = s0[POSE_Y] + sin0 * c0.offset[i];
        for (int j = 0; j < N_BODY_CIRCLES; ++j) {
            const T dx = x0 - (s1[POSE_X] + cos1 * c1.offset[j]);
            const T dy = y0 - (s1[POSE_Y] + sin1 * c1.offset[j]);
            const T d_sq = dx * dx + dy * dy;
            if ((i == 0 && j == 0) || d_sq < best_sq) best_sq = d_sq;
        }
    }
    return sqrt(best_sq) - (c0.radius + c1.radius);
}

template <typename T>
inline T collision_cost(const T* s0, const T* s1, const BodyCircles& c0, const BodyCircles& c1,
                        const JointWeights& w) {
    const T clearance = car_clearance(s0, s1, c0, c1);
    const T proximity = w.car_proximity * sq(relu(w.car_margin - clearance));
    const T crash = clearance < T(w.car_crash_margin) ? T(w.car_crash) : T(0);
    return proximity + crash;
}

// Per-car part of the configuration
struct CarConfig {
    float noise_std[NU] = {0.1f, 0.6f};
    float control_min[NU] = {-1.f, -1.f};
    float control_max[NU] = {1.f, 1.f};
};

struct DualConfig {
    int batch_size = 512;
    int horizon = 35;
    int intermediate_steps = 2;
    int delay_steps = 0;
    int max_waypoints = 64;
    int n_render = 20;
    float dt = 0.04f;
    int noise_knot_spacing = 4;  // see PlannerConfig::noise_knot_spacing
    bool motor_pid = false;
    uint64_t seed = 0;
    // How the samples are weighted:
    //   WEIGHTING_JOINT:   one softmax over ego + opponent + collision cost for both cars' controls (centralized
    //                      optimum of the sum; the other car's cost adds noise to each car's weights)
    //   WEIGHTING_PER_CAR: car i's controls are weighted by its own cost + the collision cost. Cars that are far
    //                      apart are then each exactly mppi-cpp; close together each sees the shared collision cost
    int weighting = 1;
    CarConfig cars[N_CARS];
};

struct DualStepArgs {
    DualConfig config;
    CarParams car[N_CARS];
    CostWeights weights[N_CARS];
    JointWeights joint;
    WallMap wall_map[N_CARS];       // same distance grid, each car's own body corners
    BodyCircles body[N_CARS];
    const float* state;             // (NX2)
    const float* sent_controls;     // (delay_steps, NU2)
    const float* waypoints[N_CARS]; // each (n_waypoints[i], NWP)
    int n_waypoints[N_CARS];
    const float* last_plan;         // (horizon, NU2)
    const float* noise;             // optional (batch, horizon, NU2), replaces the RNG (tests)
    uint64_t key;
};

// Four standard normal numbers for (a, b) (two Box-Muller pairs from one Philox block)
inline void normal4(uint32_t a, uint32_t b, uint64_t key, float z[4]) {
    uint32_t ctr[4] = {a, b, 0u, 0u};
    philox4x32_10(ctr, uint32_t(key), uint32_t(key >> 32));
    for (int p = 0; p < 2; ++p) {
        const float u1 = float((ctr[2 * p] >> 8) + 1u) * (1.0f / 16777216.0f);  // (0, 1]
        const float u2 = float(ctr[2 * p + 1] >> 8) * (1.0f / 16777216.0f);     // [0, 1)
        const float r = std::sqrt(-2.0f * std::log(u1));
        const float phi = 6.28318530717958647692f * u2;
        z[2 * p] = r * std::cos(phi);
        z[2 * p + 1] = r * std::sin(phi);
    }
}

// Joint sampling noise of sample b at knot time t (scaled by each car's noise_std)
inline void dual_knot_noise(int b, int t, const DualStepArgs& a, float n[NU2]) {
    normal4(uint32_t(b), uint32_t(t), a.key, n);
    for (int i = 0; i < N_CARS; ++i)
        for (int k = 0; k < NU; ++k) n[i * NU + k] *= a.config.cars[i].noise_std[k];
}

// Costs of one joint step: [ego, opponent, collision]. Adds them to acc.
inline void dual_step_cost(const DualStepArgs& a, const float* s, const float* u, const float* u_prev, int t,
                           float acc[3]) {
    const int H = a.config.horizon;
    for (int i = 0; i < N_CARS; ++i) {
        const float* si = s + i * NX;
        const float* ui = u + i * NU;
        float c = stage_cost(si, ui, a.waypoints[i], a.n_waypoints[i], a.weights[i], a.wall_map[i]);
        if (t > 0) c += smoothness_cost(ui, u_prev + i * NU, a.weights[i]);
        if (t == H - 1) c += terminal_cost(si, a.waypoints[i], a.n_waypoints[i], a.weights[i]);
        acc[i] += c;
    }
    acc[2] += collision_cost(s, s + NX, a.body[0], a.body[1], a.joint);
}

// Samples the joint controls of sample b around the shifted last plan, rolls both cars out and returns the total
// cost. q: (horizon, NU2); rollout (horizon, NX2) and parts ([ego, opponent, collision]) if not null.
inline float dual_rollout_sample(int b, const DualStepArgs& a, float* q, float* rollout, float* parts) {
    const DualConfig& c = a.config;
    const int H = c.horizon, D = c.delay_steps;
    float s[NX2];
    for (int i = 0; i < NX2; ++i) s[i] = a.state[i];
    float u[NU2], u_prev[NU2] = {0.f, 0.f, 0.f, 0.f};
    float acc[3] = {0.f, 0.f, 0.f};
    const int L = c.noise_knot_spacing > 1 ? c.noise_knot_spacing : 1;
    int knot = -1;
    float lo[NU2] = {0.f, 0.f, 0.f, 0.f}, hi[NU2] = {0.f, 0.f, 0.f, 0.f};
    for (int t = 0; t < H; ++t) {
        if (t < D) {
            for (int k = 0; k < NU2; ++k) u[k] = a.sent_controls[t * NU2 + k];
        } else {
            const int src = t + 1 < H ? t + 1 : H - 1;  // warm start: last plan shifted by one step
            float n[NU2] = {0.f, 0.f, 0.f, 0.f};
            if (b > 0) {  // sample 0 re-evaluates the shifted last plan
                if (a.noise) {
                    for (int k = 0; k < NU2; ++k) n[k] = a.noise[(size_t(b) * H + t) * NU2 + k];
                } else if (L == 1) {
                    dual_knot_noise(b, t, a, n);
                } else {
                    const int kk = (t - D) / L;
                    if (kk != knot) {
                        knot = kk;
                        dual_knot_noise(b, D + kk * L, a, lo);
                        dual_knot_noise(b, D + (kk + 1) * L, a, hi);
                    }
                    const float f = float(t - D - kk * L) / float(L);
                    for (int k = 0; k < NU2; ++k) n[k] = lo[k] + f * (hi[k] - lo[k]);
                }
            }
            for (int i = 0; i < N_CARS; ++i)
                for (int k = 0; k < NU; ++k) {
                    const int j = i * NU + k;
                    u[j] = clip(a.last_plan[src * NU2 + j] + n[j], c.cars[i].control_min[k], c.cars[i].control_max[k]);
                }
        }
        for (int k = 0; k < NU2; ++k) q[t * NU2 + k] = u[k];

        for (int i = 0; i < N_CARS; ++i)
            car_step(s + i * NX, u + i * NU, a.car[i], c.dt, c.intermediate_steps, c.motor_pid);
        dual_step_cost(a, s, u, u_prev, t, acc);
        for (int k = 0; k < NU2; ++k) u_prev[k] = u[k];
        if (rollout)
            for (int i = 0; i < NX2; ++i) rollout[t * NX2 + i] = s[i];
    }
    if (parts)
        for (int k = 0; k < 3; ++k) parts[k] = acc[k];
    return acc[0] + acc[1] + acc[2];
}

// Joint states after each control of plan (horizon, NU2) to trajectory (horizon, NX2); returns the plan's cost
// parts [ego, opponent, collision] in parts (if not null)
inline void dual_plan_trajectory(const DualStepArgs& a, const float* plan, float* trajectory, float* parts) {
    float s[NX2];
    for (int i = 0; i < NX2; ++i) s[i] = a.state[i];
    float acc[3] = {0.f, 0.f, 0.f};
    for (int t = 0; t < a.config.horizon; ++t) {
        const float* u = plan + t * NU2;
        for (int i = 0; i < N_CARS; ++i)
            car_step(s + i * NX, u + i * NU, a.car[i], a.config.dt, a.config.intermediate_steps, a.config.motor_pid);
        dual_step_cost(a, s, u, t > 0 ? u - NU2 : u, t, acc);
        for (int i = 0; i < NX2; ++i) trajectory[t * NX2 + i] = s[i];
    }
    if (parts)
        for (int k = 0; k < 3; ++k) parts[k] = acc[k];
}

}  // namespace mppi
