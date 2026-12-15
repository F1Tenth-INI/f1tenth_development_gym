// MPPI on a SYCL device (Intel GPUs incl. integrated Arc, or the CPU through OpenCL). Needs Intel oneAPI DPC++.
//
// One control step is two kernels:
//   1. rollouts: one work-item per sample (mppi::rollout_sample), all in registers
//   2. weighting: one work-group computes the softmax weights, the weighted plan and its trajectory
// Inputs (state, waypoints, delayed controls) go to the device in one copy, results come back in one copy.
#pragma once

#include <string>

#include <sycl/sycl.hpp>

#include "mppi_core/mppi.hpp"

namespace mppi {

class MPPISycl {
public:
    // device: "gpu", "cpu" or "" (SYCL default selector, which prefers a GPU)
    MPPISycl(const std::string& device, const PlannerConfig& config, const CarParams& car_params,
             const CostWeights& weights, const float* wall_distance, int wall_height, int wall_width,
             const float wall_meta[5], const float corners[4][2]);
    ~MPPISycl();
    MPPISycl(const MPPISycl&) = delete;
    MPPISycl& operator=(const MPPISycl&) = delete;

    // One MPPI step, see MPPICpu::plan
    void plan(const float* state, const float* waypoints, int n_waypoints, const float* sent_controls,
              const float* noise, const float* opponents, int n_opponents, int opponent_columns, float* out_plan,
              float* out_trajectory, float* out_costs, float* out_rollouts);

    void reset();  // forget the warm start
    void set_weights(const CostWeights& weights) { weights_ = weights; }
    void set_opponent_params(const OpponentParams& params) { opponent_params_ = params; }
    std::string device_name() const;
    const PlannerConfig& config() const { return config_; }

private:
    PlannerConfig config_;
    CarParams car_params_;
    CostWeights weights_;
    OpponentParams opponent_params_{};  // zeros: no opponent cost until set
    sycl::queue queue_;
    uint64_t step_counter_ = 0;

    // Device memory
    float* wall_distance_ = nullptr;
    WallMap wall_map_{};
    float* inputs_ = nullptr;   // [state | sent controls | waypoints (max) | opponents (max)]
    float* last_plan_ = nullptr;
    float* q_batch_ = nullptr;  // (batch, horizon, 2) sampled controls
    float* noise_ = nullptr;    // optional external noise
    float* outputs_ = nullptr;  // [plan | trajectory | costs | rollouts]

    // Pinned host staging memory
    float* inputs_host_ = nullptr;
    float* outputs_host_ = nullptr;

    size_t n_inputs_ = 0, n_outputs_ = 0, off_opponents_ = 0;
    size_t off_plan_ = 0, off_traj_ = 0, off_costs_ = 0, off_rollouts_ = 0;
};

}  // namespace mppi
