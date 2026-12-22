// Dual-agent MPPI on the CPU (mppi-dual-agent): the joint samples of two cars on mppi-cpp's thread pool.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "mppi_core/dual.hpp"
#include "mppi_cpu.hpp"

namespace mppi {

class MPPIDualCpu {
public:
    // car_params / weights / corners: [ego, opponent]. lengths / widths: body size of each car (car-car collision).
    MPPIDualCpu(int n_threads, const DualConfig& config, const CarParams car_params[N_CARS],
                const CostWeights weights[N_CARS], const JointWeights& joint, const float* wall_distance,
                int wall_height, int wall_width, const float wall_meta[5], const float corners[N_CARS][4][2],
                const float lengths[N_CARS], const float widths[N_CARS], bool high_priority = true);

    // One joint MPPI step. state: (2 * 10) [ego, opponent]; waypoints: per car (n_i, 10); sent_controls:
    // (delay_steps, 4); noise: optional (batch_size, horizon, 4). Outputs: plan (horizon, 4) [ego steer, ego accel,
    // opp steer, opp accel], plan trajectory (horizon, 20), total cost per sample (batch_size), the plan's cost
    // parts (3) [ego, opponent, collision], the first n_render rollouts (n_render, horizon, 20).
    void plan(const float* state, const float* waypoints0, int n_waypoints0, const float* waypoints1,
              int n_waypoints1, const float* sent_controls, const float* noise, float* out_plan,
              float* out_trajectory, float* out_costs, float* out_plan_cost_parts, float* out_rollouts);

    void reset();
    void set_weights(int car, const CostWeights& weights);
    void set_joint_weights(const JointWeights& joint) { joint_ = joint; }
    std::string device_name() const;
    const DualConfig& config() const { return config_; }

private:
    DualConfig config_;
    CarParams car_params_[N_CARS];
    CostWeights weights_[N_CARS];
    JointWeights joint_;
    BodyCircles body_[N_CARS];
    std::vector<float> wall_distance_;
    WallMap wall_map_[N_CARS];
    std::vector<float> last_plan_, q_batch_, costs_, parts_, weights_buf_;
    uint64_t step_counter_ = 0;
    ThreadPool pool_;
};

}  // namespace mppi
