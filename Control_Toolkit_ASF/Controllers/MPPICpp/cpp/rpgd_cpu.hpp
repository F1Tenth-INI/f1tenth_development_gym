// RPGD on the CPU: the plans of the population are optimized in parallel on the thread pool of mppi_cpu.hpp,
// each plan's gradient steps run in one task (see mppi_core/rpgd.hpp). The population management (elites,
// resampling, time shift) stays in Python, see rpgd_cpp_planner.py.
#pragma once

#include <string>
#include <vector>

#include "mppi_core/rpgd.hpp"
#include "mppi_cpu.hpp"

namespace mppi {

class RPGDCpu {
public:
    // n_threads <= 0: as MPPICpu
    RPGDCpu(int n_threads, const RpgdConfig& config, const CarParams& car_params, const CostWeights& weights,
            const float* wall_distance, int wall_height, int wall_width, const float wall_meta[5],
            const float corners[4][2], bool high_priority = true);

    // Gradient steps on all plans. q, adam_m, adam_v: (batch_size, horizon, 2), updated in place. adam_step:
    // steps done before. opponents: (n_opponents, horizon, opponent_columns) predictions as in MPPICpu::plan.
    // Outputs: cost of each final plan (batch_size), its states (batch_size, horizon, 10).
    void optimize(const float* state, const float* waypoints, int n_waypoints, const float* opponents,
                  int n_opponents, int opponent_columns, float* q, float* adam_m, float* adam_v, int adam_step,
                  float* out_costs, float* out_trajectories);

    // Cost of one plan (horizon, 2) and its gradient (horizon, 2), for tests
    float cost_and_grad(const float* state, const float* waypoints, int n_waypoints, const float* opponents,
                        int n_opponents, int opponent_columns, const float* q, float* grad);

    void set_weights(const CostWeights& weights) { weights_ = weights; }
    void set_opponent_params(const OpponentParams& params) { opponent_params_ = params; }
    std::string device_name() const;
    const RpgdConfig& config() const { return config_; }

private:
    SequenceArgs args(const float* state, const float* waypoints, int n_waypoints, const float* opponents,
                      int n_opponents, int opponent_columns) const;

    RpgdConfig config_;
    CarParams car_params_;
    CostWeights weights_;
    OpponentParams opponent_params_{};  // zeros: no opponent cost until set
    std::vector<float> wall_distance_;
    WallMap wall_map_{};
    std::vector<GradWorkspace> workspaces_;  // one per plan
    std::vector<float> grads_;               // (batch_size, horizon, 2) scratch
    ThreadPool pool_;
};

}  // namespace mppi
