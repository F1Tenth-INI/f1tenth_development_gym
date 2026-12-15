#include "rpgd_cpu.hpp"

#include <algorithm>
#include <stdexcept>

namespace mppi {

RPGDCpu::RPGDCpu(int n_threads, const RpgdConfig& config, const CarParams& car_params, const CostWeights& weights,
                 const float* wall_distance, int wall_height, int wall_width, const float wall_meta[5],
                 const float corners[4][2], bool high_priority)
    // Plans are the unit of work: more threads than plans would only wait
    : config_(config), car_params_(car_params), weights_(weights),
      pool_(std::min(resolve_threads(n_threads), std::max(config.batch_size, 1)), high_priority) {
    const int B = config_.batch_size, H = config_.horizon;
    if (B < 1 || H < 2 || config_.intermediate_steps < 1 || config_.gradient_steps < 0 || config_.fixed_steps < 0
        || config_.fixed_steps >= H)
        throw std::invalid_argument("RPGDCpu: bad config");

    wall_distance_.assign(wall_distance, wall_distance + size_t(wall_height) * wall_width);
    wall_map_.distance = wall_distance_.data();
    wall_map_.height = wall_height;
    wall_map_.width = wall_width;
    wall_map_.origin_x = wall_meta[0];
    wall_map_.origin_y = wall_meta[1];
    wall_map_.rot_cos = wall_meta[2];
    wall_map_.rot_sin = wall_meta[3];
    wall_map_.resolution = wall_meta[4];
    for (int k = 0; k < 4; ++k) {
        wall_map_.corners[k][0] = corners[k][0];
        wall_map_.corners[k][1] = corners[k][1];
    }
    workspaces_.resize(B);
    grads_.assign(size_t(B) * H * NU, 0.f);
}

std::string RPGDCpu::device_name() const { return "CPU (" + std::to_string(pool_.size()) + " threads)"; }

SequenceArgs RPGDCpu::args(const float* state, const float* waypoints, int n_waypoints, const float* opponents,
                           int n_opponents, int opponent_columns) const {
    if (n_waypoints < 1 || n_waypoints > config_.max_waypoints)
        throw std::invalid_argument("RPGDCpu: number of waypoints out of range");
    check_opponents(n_opponents, opponent_columns, n_opponents, opponents);  // no upper bound on the CPU
    SequenceArgs a;
    a.car = car_params_;
    a.weights = weights_;
    a.wall_map = wall_map_;
    a.state = state;
    a.waypoints = waypoints;
    a.n_waypoints = n_waypoints;
    a.opponents.data = opponents;
    a.opponents.n = n_opponents;
    a.opponents.horizon = config_.horizon;
    a.opponents.columns = opponent_columns;
    a.opponents.params = opponent_params_;
    a.horizon = config_.horizon;
    a.intermediate_steps = config_.intermediate_steps;
    a.dt = config_.dt;
    a.motor_pid = config_.motor_pid;
    return a;
}

void RPGDCpu::optimize(const float* state, const float* waypoints, int n_waypoints, const float* opponents,
                       int n_opponents, int opponent_columns, float* q, float* adam_m, float* adam_v,
                       int adam_step, float* out_costs, float* out_trajectories) {
    const SequenceArgs a = args(state, waypoints, n_waypoints, opponents, n_opponents, opponent_columns);
    const size_t plan_size = size_t(config_.horizon) * NU;
    pool_.parallel_for(config_.batch_size, [&](int b) {
        const size_t o = size_t(b) * plan_size;
        float* trajectory = out_trajectories ? out_trajectories + size_t(b) * config_.horizon * NX : nullptr;
        out_costs[b] = rpgd_optimize_plan(a, config_, adam_step, q + o, adam_m + o, adam_v + o, grads_.data() + o,
                                          workspaces_[b], trajectory);
    });
}

float RPGDCpu::cost_and_grad(const float* state, const float* waypoints, int n_waypoints, const float* opponents,
                             int n_opponents, int opponent_columns, const float* q, float* grad) {
    return mppi::cost_and_grad(args(state, waypoints, n_waypoints, opponents, n_opponents, opponent_columns), q, grad,
                               workspaces_[0]);
}

}  // namespace mppi
