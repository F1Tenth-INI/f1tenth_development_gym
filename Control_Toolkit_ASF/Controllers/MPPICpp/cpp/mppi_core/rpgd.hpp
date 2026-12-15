// RPGD per sample: port of rpgd_process_observation_jax (Control_Toolkit_ASF/Controllers/MPPILite/rpgd_jax_planner.py).
// Each plan of the population is optimized on its own: gradient of its total cost (car model + shared cost, the
// same code as MPPI) by reverse-mode AD (ad.hpp), clipped, then an Adam step and the control bounds.
#pragma once

#include <cmath>
#include <vector>

#include "ad.hpp"
#include "cost.hpp"
#include "opponent_cost.hpp"

namespace mppi {

struct RpgdConfig {
    int batch_size = 8;
    int horizon = 40;
    int intermediate_steps = 1;
    int gradient_steps = 10;
    // The first fixed_steps controls of each plan are not optimized: the controls already sent but not applied yet
    // (control delay). The caller sets them, so the cost (incl. smoothness) sees the real start of the plan.
    int fixed_steps = 0;
    int max_waypoints = 64;
    float dt = 0.04f;
    float learning_rate = 0.01f;
    double beta1 = 0.9, beta2 = 0.999;  // double: 1 - beta is rounded once to float, as in JAX (Python floats)
    float eps = 1e-8f;
    float grad_clip = 5.0f;  // each gradient entry is clipped to [-grad_clip, grad_clip]
    float control_min[NU] = {-0.4f, -10.f};
    float control_max[NU] = {0.4f, 10.f};
    bool motor_pid = false;
};

// What the cost of one plan depends on
struct SequenceArgs {
    CarParams car;
    CostWeights weights;
    WallMap wall_map;
    const float* state;      // (NX)
    const float* waypoints;  // (n_waypoints, NWP)
    int n_waypoints;
    Opponents opponents;     // predicted opponents (n = 0: none)
    int horizon, intermediate_steps;
    float dt;
    bool motor_pid;
};

// Total cost of the plan q (horizon, NU) from the state, as cost_function_sequence_jax summed. If trajectory is not
// null, the states after each control are written to it (horizon, NX).
template <typename T>
inline T sequence_cost(const SequenceArgs& a, const T* q, float* trajectory) {
    T s[NX];
    for (int i = 0; i < NX; ++i) s[i] = T(a.state[i]);
    T total = T(0);
    for (int t = 0; t < a.horizon; ++t) {
        const T* u = q + t * NU;
        car_step(s, u, a.car, a.dt, a.intermediate_steps, a.motor_pid);
        total += stage_cost(s, u, a.waypoints, a.n_waypoints, a.weights, a.wall_map);
        total += opponent_cost(s, a.opponents, t);
        if (t > 0) total += smoothness_cost(u, u - NU, a.weights);
        if (t == a.horizon - 1) total += terminal_cost(s, a.waypoints, a.n_waypoints, a.weights);
        if (trajectory)
            for (int i = 0; i < NX; ++i) trajectory[t * NX + i] = value(s[i]);
    }
    return total;
}

// Scratch memory of one thread: the tape and the plan as tape inputs
struct GradWorkspace {
    ad::Tape tape;
    std::vector<Var> q;
};

// Cost of plan q (horizon, NU) and its gradient d cost / d q, written to grad (horizon, NU)
inline float cost_and_grad(const SequenceArgs& a, const float* q, float* grad, GradWorkspace& ws) {
    const int n = a.horizon * NU;
    ws.tape.clear();
    ws.q.resize(n);
    for (int j = 0; j < n; ++j) ws.q[j] = Var::input(q[j], ws.tape);  // nodes 0 .. n-1
    const Var cost = sequence_cost(a, ws.q.data(), nullptr);
    ws.tape.backward(cost.i);
    for (int j = 0; j < n; ++j) grad[j] = ws.tape.adjoint[j];  // zeros if the cost does not depend on q
    return cost.v;
}

// gradient_steps Adam steps on plan q (horizon, NU) with moments m, v (same shape), all updated in place, except
// the first fixed_steps controls.
// adam_step: steps done before (the bias correction continues from it, as in the JAX planner). grad: scratch
// (horizon, NU). Returns the cost of the final plan and writes its states to trajectory (horizon, NX) if not null.
inline float rpgd_optimize_plan(const SequenceArgs& a, const RpgdConfig& c, int adam_step, float* q, float* m,
                                float* v, float* grad, GradWorkspace& ws, float* trajectory) {
    const int n = a.horizon * NU;
    const float b1 = float(c.beta1), b2 = float(c.beta2);
    const float one_minus_b1 = float(1.0 - c.beta1), one_minus_b2 = float(1.0 - c.beta2);
    for (int k = 0; k < c.gradient_steps; ++k) {
        cost_and_grad(a, q, grad, ws);
        const float t = float(adam_step + k + 1);
        const float bias1 = 1.f - std::pow(b1, t), bias2 = 1.f - std::pow(b2, t);
        for (int j = c.fixed_steps * NU; j < n; ++j) {
            const float g = clip(grad[j], -c.grad_clip, c.grad_clip);
            m[j] = b1 * m[j] + one_minus_b1 * g;
            v[j] = b2 * v[j] + one_minus_b2 * (g * g);
            const float m_hat = m[j] / bias1, v_hat = v[j] / bias2;
            const int d = j % NU;
            q[j] = clip(q[j] - c.learning_rate * m_hat / (std::sqrt(v_hat) + c.eps), c.control_min[d], c.control_max[d]);
        }
    }
    return sequence_cost(a, q, trajectory);
}

}  // namespace mppi
