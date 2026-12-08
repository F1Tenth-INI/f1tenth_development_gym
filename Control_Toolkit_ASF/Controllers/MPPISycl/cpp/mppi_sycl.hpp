// MPPI planner on a SYCL device (Intel GPUs incl. integrated Arc, or the CPU through OpenCL).
//
// One control step is two kernels:
//   1. rollouts: one work-item per sample. It draws its noise, simulates the car over the horizon and sums its
//      cost, all in registers. No kernel per horizon step, unlike the PyTorch version.
//   2. weighting: one work-group computes the softmax weights, the weighted plan and its trajectory.
// Inputs (state, waypoints, delayed controls) go to the device in one copy, results come back in one copy.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>

#include "mppi_core/cost.hpp"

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
    float control_min[NU] = {-1.f, -1.f};
    float control_max[NU] = {1.f, 1.f};
    bool motor_pid = false;
    uint64_t seed = 0;
};

class MPPISycl {
public:
    // device: "gpu", "cpu" or "" (SYCL default selector, which prefers a GPU)
    MPPISycl(const std::string& device, const PlannerConfig& config, const CarParams& car_params,
             const CostWeights& weights, const float* wall_distance, int wall_height, int wall_width,
             const float wall_meta[5], const float corners[4][2]);
    ~MPPISycl();
    MPPISycl(const MPPISycl&) = delete;
    MPPISycl& operator=(const MPPISycl&) = delete;

    // One MPPI step. sent_controls: (delay_steps, 2), noise: optional (batch_size, horizon, 2) instead of the
    // internal RNG (for tests). Outputs: plan (horizon, 2), plan trajectory (horizon, 10), total cost per
    // sample (batch_size), the first n_render rollouts (n_render, horizon, 10).
    void plan(const float* state, const float* waypoints, int n_waypoints, const float* sent_controls,
              const float* noise, float* out_plan, float* out_trajectory, float* out_costs, float* out_rollouts);

    void reset();  // forget the warm start
    void set_weights(const CostWeights& weights) { weights_ = weights; }
    std::string device_name() const;
    const PlannerConfig& config() const { return config_; }

private:
    PlannerConfig config_;
    CarParams car_params_;
    CostWeights weights_;
    sycl::queue queue_;
    uint64_t step_counter_ = 0;

    // Device memory
    float* wall_distance_ = nullptr;
    WallMap wall_map_{};
    float* inputs_ = nullptr;   // [state | sent controls | waypoints]
    float* last_plan_ = nullptr;
    float* q_batch_ = nullptr;  // (batch, horizon, 2) sampled controls
    float* noise_ = nullptr;    // optional external noise
    float* outputs_ = nullptr;  // [plan | trajectory | costs | rollouts]

    // Pinned host staging memory
    float* inputs_host_ = nullptr;
    float* outputs_host_ = nullptr;

    size_t n_inputs_ = 0, n_outputs_ = 0;
    size_t off_plan_ = 0, off_traj_ = 0, off_costs_ = 0, off_rollouts_ = 0;
};

}  // namespace mppi
