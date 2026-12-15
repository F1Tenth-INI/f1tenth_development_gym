#include "mppi_sycl.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>


namespace mppi {

namespace {

sycl::queue make_queue(const std::string& device) {
    const sycl::property_list props{sycl::property::queue::in_order()};
    if (device == "gpu") return sycl::queue(sycl::gpu_selector_v, props);
    if (device == "cpu") return sycl::queue(sycl::cpu_selector_v, props);
    if (device.empty() || device == "default") return sycl::queue(sycl::default_selector_v, props);
    throw std::invalid_argument("MPPISycl: device must be 'gpu', 'cpu' or '' (default), got '" + device + "'");
}

}  // namespace

MPPISycl::MPPISycl(const std::string& device, const PlannerConfig& config, const CarParams& car_params,
                   const CostWeights& weights, const float* wall_distance, int wall_height, int wall_width,
                   const float wall_meta[5], const float corners[4][2])
    : config_(config), car_params_(car_params), weights_(weights), queue_(make_queue(device)) {
    const int B = config_.batch_size, H = config_.horizon;
    if (B < 1 || H < 2 || config_.intermediate_steps < 1) throw std::invalid_argument("MPPISycl: bad config");
    if (config_.delay_steps < 0 || config_.delay_steps >= H) throw std::invalid_argument("MPPISycl: delay_steps");
    if (H > 128) throw std::invalid_argument("MPPISycl: horizon > 128");
    config_.n_render = std::min(std::max(config_.n_render, 0), B);

    const size_t n_wall = size_t(wall_height) * wall_width;
    wall_distance_ = sycl::malloc_device<float>(n_wall, queue_);
    queue_.memcpy(wall_distance_, wall_distance, n_wall * sizeof(float));
    wall_map_.distance = wall_distance_;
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

    off_opponents_ = NX + size_t(config_.delay_steps) * NU + size_t(config_.max_waypoints) * NWP;
    n_inputs_ = off_opponents_ + size_t(std::max(config_.max_opponents, 0)) * H * MAX_OPPONENT_COLUMNS;
    off_plan_ = 0;
    off_traj_ = off_plan_ + size_t(H) * NU;
    off_costs_ = off_traj_ + size_t(H) * NX;
    off_rollouts_ = off_costs_ + size_t(B);
    n_outputs_ = off_rollouts_ + size_t(config_.n_render) * H * NX;

    inputs_ = sycl::malloc_device<float>(n_inputs_, queue_);
    last_plan_ = sycl::malloc_device<float>(size_t(H) * NU, queue_);
    q_batch_ = sycl::malloc_device<float>(size_t(B) * H * NU, queue_);
    outputs_ = sycl::malloc_device<float>(n_outputs_, queue_);
    inputs_host_ = sycl::malloc_host<float>(n_inputs_, queue_);
    outputs_host_ = sycl::malloc_host<float>(n_outputs_, queue_);
    reset();
}

MPPISycl::~MPPISycl() {
    queue_.wait();
    for (float* p : {wall_distance_, inputs_, last_plan_, q_batch_, noise_, outputs_, inputs_host_, outputs_host_})
        if (p) sycl::free(p, queue_);
}

void MPPISycl::reset() {
    queue_.memset(last_plan_, 0, size_t(config_.horizon) * NU * sizeof(float)).wait();
}

std::string MPPISycl::device_name() const {
    return queue_.get_device().get_info<sycl::info::device::name>();
}

void MPPISycl::plan(const float* state, const float* waypoints, int n_waypoints, const float* sent_controls,
                    const float* noise, const float* opponents, int n_opponents, int opponent_columns,
                    float* out_plan, float* out_trajectory, float* out_costs, float* out_rollouts) {
    const int B = config_.batch_size, H = config_.horizon, D = config_.delay_steps;
    if (n_waypoints < 1 || n_waypoints > config_.max_waypoints)
        throw std::invalid_argument("MPPISycl::plan: number of waypoints out of range");
    check_opponents(n_opponents, opponent_columns, config_.max_opponents, opponents);

    // Inputs to the device in one copy
    std::memcpy(inputs_host_, state, NX * sizeof(float));
    if (D > 0) std::memcpy(inputs_host_ + NX, sent_controls, size_t(D) * NU * sizeof(float));
    std::memcpy(inputs_host_ + NX + D * NU, waypoints, size_t(n_waypoints) * NWP * sizeof(float));
    const size_t n_opponent_values = size_t(n_opponents) * H * opponent_columns;
    if (n_opponent_values > 0)
        std::memcpy(inputs_host_ + off_opponents_, opponents, n_opponent_values * sizeof(float));
    const size_t n_copy = n_opponent_values > 0 ? off_opponents_ + n_opponent_values
                                                : NX + size_t(D) * NU + size_t(n_waypoints) * NWP;
    queue_.memcpy(inputs_, inputs_host_, n_copy * sizeof(float));
    if (noise) {
        if (!noise_) noise_ = sycl::malloc_device<float>(size_t(B) * H * NU, queue_);
        queue_.memcpy(noise_, noise, size_t(B) * H * NU * sizeof(float));
    }

    StepArgs a;
    a.config = config_;
    a.car = car_params_;
    a.weights = weights_;
    a.wall_map = wall_map_;
    a.state = inputs_;
    a.sent_controls = inputs_ + NX;
    a.waypoints = inputs_ + NX + D * NU;
    a.n_waypoints = n_waypoints;
    a.opponents.data = inputs_ + off_opponents_;
    a.opponents.n = n_opponents;
    a.opponents.horizon = H;
    a.opponents.columns = opponent_columns;
    a.opponents.params = opponent_params_;
    a.last_plan = last_plan_;
    a.noise = noise ? noise_ : nullptr;
    a.key = step_key(config_.seed, step_counter_++);
    float* q_batch = q_batch_;
    float* out = outputs_;
    float* new_plan = last_plan_;
    const int n_render = config_.n_render;
    const size_t off_costs = off_costs_, off_rollouts = off_rollouts_, off_plan = off_plan_, off_traj = off_traj_;

    // 1. Rollouts: one work-item per sample
    queue_.parallel_for(sycl::range<1>(B), [=](sycl::id<1> idx) {
        const int b = int(idx[0]);
        float* rollout = b < n_render ? out + off_rollouts + size_t(b) * H * NX : nullptr;
        out[off_costs + b] = rollout_sample(b, a, q_batch + size_t(b) * H * NU, rollout);
    });

    // 2. Weighting and the plan's trajectory: one work-group
    const size_t max_wg = queue_.get_device().get_info<sycl::info::device::max_work_group_size>();
    const size_t wg = std::min<size_t>(256, max_wg);
    queue_.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> weights_local(sycl::range<1>(B), h);
        sycl::local_accessor<float, 1> plan_local(sycl::range<1>(size_t(H) * NU), h);
        h.parallel_for(sycl::nd_range<1>(wg, wg), [=](sycl::nd_item<1> it) {
            const auto g = it.get_group();
            const int lid = int(it.get_local_id(0)), n = int(it.get_local_range(0));
            const float* costs = out + off_costs;

            float m = 3.0e38f;
            for (int b = lid; b < B; b += n) m = sycl::fmin(m, costs[b]);
            const float min_cost = sycl::reduce_over_group(g, m, sycl::minimum<float>());

            float sum = 0.f;
            for (int b = lid; b < B; b += n) {
                const float e = sycl::exp(-(costs[b] - min_cost) / a.weights.temperature);
                weights_local[b] = e;
                sum += e;
            }
            const float total = sycl::reduce_over_group(g, sum, sycl::plus<float>());

            for (int j = 0; j < H * NU; ++j) {
                float partial = 0.f;
                for (int b = lid; b < B; b += n) partial += weights_local[b] * q_batch[size_t(b) * H * NU + j];
                const float v = sycl::reduce_over_group(g, partial, sycl::plus<float>());
                if (lid == 0) {
                    plan_local[j] = v / total;
                    out[off_plan + j] = v / total;
                    new_plan[j] = v / total;  // warm start of the next step
                }
            }
            sycl::group_barrier(g);

            if (lid == 0) {
                float plan_private[2 * 128];
                for (int j = 0; j < H * NU; ++j) plan_private[j] = plan_local[j];
                plan_trajectory(a, plan_private, out + off_traj);
            }
        });
    });

    // Results back in one copy
    queue_.memcpy(outputs_host_, outputs_, n_outputs_ * sizeof(float)).wait();
    std::memcpy(out_plan, outputs_host_ + off_plan_, size_t(H) * NU * sizeof(float));
    std::memcpy(out_trajectory, outputs_host_ + off_traj_, size_t(H) * NX * sizeof(float));
    std::memcpy(out_costs, outputs_host_ + off_costs_, size_t(B) * sizeof(float));
    if (out_rollouts && config_.n_render > 0)
        std::memcpy(out_rollouts, outputs_host_ + off_rollouts_, size_t(config_.n_render) * H * NX * sizeof(float));
}

}  // namespace mppi
