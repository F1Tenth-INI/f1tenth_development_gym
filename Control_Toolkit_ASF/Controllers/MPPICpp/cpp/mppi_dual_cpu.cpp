#include "mppi_dual_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace mppi {

MPPIDualCpu::MPPIDualCpu(int n_threads, const DualConfig& config, const CarParams car_params[N_CARS],
                         const CostWeights weights[N_CARS], const JointWeights& joint, const float* wall_distance,
                         int wall_height, int wall_width, const float wall_meta[5],
                         const float corners[N_CARS][4][2], const float lengths[N_CARS], const float widths[N_CARS],
                         bool high_priority)
    : config_(config), joint_(joint), pool_(resolve_threads(n_threads), high_priority) {
    const int B = config_.batch_size, H = config_.horizon;
    if (B < 1 || H < 2 || config_.intermediate_steps < 1) throw std::invalid_argument("MPPIDualCpu: bad config");
    if (config_.delay_steps < 0 || config_.delay_steps >= H) throw std::invalid_argument("MPPIDualCpu: delay_steps");
    config_.n_render = std::min(std::max(config_.n_render, 0), B);

    wall_distance_.assign(wall_distance, wall_distance + size_t(wall_height) * wall_width);
    for (int i = 0; i < N_CARS; ++i) {
        car_params_[i] = car_params[i];
        weights_[i] = weights[i];
        body_[i] = make_body_circles(lengths[i], widths[i]);
        WallMap& wm = wall_map_[i];
        wm.distance = wall_distance_.data();
        wm.height = wall_height;
        wm.width = wall_width;
        wm.origin_x = wall_meta[0];
        wm.origin_y = wall_meta[1];
        wm.rot_cos = wall_meta[2];
        wm.rot_sin = wall_meta[3];
        wm.resolution = wall_meta[4];
        for (int k = 0; k < 4; ++k) {
            wm.corners[k][0] = corners[i][k][0];
            wm.corners[k][1] = corners[i][k][1];
        }
    }
    last_plan_.assign(size_t(H) * NU2, 0.f);
    q_batch_.assign(size_t(B) * H * NU2, 0.f);
    if (config_.weighting != WEIGHTING_JOINT && config_.weighting != WEIGHTING_PER_CAR)
        throw std::invalid_argument("MPPIDualCpu: weighting must be 0 (joint) or 1 (per car)");
    costs_.assign(B, 0.f);
    parts_.assign(size_t(B) * 3, 0.f);
    weights_buf_.assign(B, 0.f);
}

void MPPIDualCpu::reset() { std::fill(last_plan_.begin(), last_plan_.end(), 0.f); }

void MPPIDualCpu::set_weights(int car, const CostWeights& weights) {
    if (car < 0 || car >= N_CARS) throw std::invalid_argument("MPPIDualCpu::set_weights: car must be 0 or 1");
    weights_[car] = weights;
}

std::string MPPIDualCpu::device_name() const { return "CPU (" + std::to_string(pool_.size()) + " threads)"; }

void MPPIDualCpu::plan(const float* state, const float* waypoints0, int n_waypoints0, const float* waypoints1,
                       int n_waypoints1, const float* sent_controls, const float* noise, float* out_plan,
                       float* out_trajectory, float* out_costs, float* out_plan_cost_parts, float* out_rollouts) {
    const int B = config_.batch_size, H = config_.horizon;
    for (int n : {n_waypoints0, n_waypoints1})
        if (n < 1 || n > config_.max_waypoints)
            throw std::invalid_argument("MPPIDualCpu::plan: number of waypoints out of range");

    DualStepArgs a;
    a.config = config_;
    a.joint = joint_;
    for (int i = 0; i < N_CARS; ++i) {
        a.car[i] = car_params_[i];
        a.weights[i] = weights_[i];
        a.wall_map[i] = wall_map_[i];
        a.body[i] = body_[i];
    }
    a.state = state;
    a.sent_controls = sent_controls;
    a.waypoints[0] = waypoints0;
    a.waypoints[1] = waypoints1;
    a.n_waypoints[0] = n_waypoints0;
    a.n_waypoints[1] = n_waypoints1;
    a.last_plan = last_plan_.data();
    a.noise = noise;
    a.key = step_key(config_.seed, step_counter_++);

    const int n_render = out_rollouts ? config_.n_render : 0;
    float* q_batch = q_batch_.data();
    float* costs = costs_.data();
    float* parts = parts_.data();
    pool_.parallel_for(B, [&](int b) {
        float* rollout = b < n_render ? out_rollouts + size_t(b) * H * NX2 : nullptr;
        costs[b] = dual_rollout_sample(b, a, q_batch + size_t(b) * H * NU2, rollout, parts + size_t(b) * 3);
    });

    // Softmax weights and the weighted plan: one weighting for both cars (joint), or one per car (own + collision)
    std::fill(last_plan_.begin(), last_plan_.end(), 0.f);
    const int n_weightings = config_.weighting == WEIGHTING_JOINT ? 1 : N_CARS;
    for (int i = 0; i < n_weightings; ++i) {
        auto cost_of = [&](int b) {
            const float* p = parts + size_t(b) * 3;
            return config_.weighting == WEIGHTING_JOINT ? costs[b] : p[i] + p[2];
        };
        float min_cost = cost_of(0);
        for (int b = 1; b < B; ++b) min_cost = std::min(min_cost, cost_of(b));
        float total = 0.f;
        for (int b = 0; b < B; ++b) {
            weights_buf_[b] = std::exp(-(cost_of(b) - min_cost) / joint_.temperature);
            total += weights_buf_[b];
        }
        // Control columns of this weighting: all (joint) or car i's
        const int k0 = n_weightings == 1 ? 0 : i * NU, k1 = n_weightings == 1 ? NU2 : (i + 1) * NU;
        for (int b = 0; b < B; ++b) {
            const float w = weights_buf_[b] / total;
            const float* q = q_batch + size_t(b) * H * NU2;
            for (int t = 0; t < H; ++t)
                for (int k = k0; k < k1; ++k) last_plan_[t * NU2 + k] += w * q[t * NU2 + k];
        }
    }

    std::memcpy(out_plan, last_plan_.data(), size_t(H) * NU2 * sizeof(float));
    std::memcpy(out_costs, costs, size_t(B) * sizeof(float));
    dual_plan_trajectory(a, last_plan_.data(), out_trajectory, out_plan_cost_parts);
}

}  // namespace mppi
