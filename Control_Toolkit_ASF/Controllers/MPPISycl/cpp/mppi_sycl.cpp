#include "mppi_sycl.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "mppi_core/rng.hpp"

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

    n_inputs_ = NX + size_t(config_.delay_steps) * NU + size_t(config_.max_waypoints) * NWP;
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
                    const float* noise, float* out_plan, float* out_trajectory, float* out_costs,
                    float* out_rollouts) {
    const int B = config_.batch_size, H = config_.horizon, D = config_.delay_steps;
    if (n_waypoints < 1 || n_waypoints > config_.max_waypoints)
        throw std::invalid_argument("MPPISycl::plan: number of waypoints out of range");

    // Inputs to the device in one copy
    std::memcpy(inputs_host_, state, NX * sizeof(float));
    if (D > 0) std::memcpy(inputs_host_ + NX, sent_controls, size_t(D) * NU * sizeof(float));
    std::memcpy(inputs_host_ + NX + D * NU, waypoints, size_t(n_waypoints) * NWP * sizeof(float));
    queue_.memcpy(inputs_, inputs_host_, (NX + size_t(D) * NU + size_t(n_waypoints) * NWP) * sizeof(float));
    if (noise) {
        if (!noise_) noise_ = sycl::malloc_device<float>(size_t(B) * H * NU, queue_);
        queue_.memcpy(noise_, noise, size_t(B) * H * NU * sizeof(float));
    }

    // Kernel arguments (captured by value)
    const CarParams p = car_params_;
    const CostWeights w = weights_;
    const WallMap wm = wall_map_;
    const int substeps = config_.intermediate_steps, n_render = config_.n_render;
    const bool motor_pid = config_.motor_pid;
    const float dt = config_.dt;
    const float std0 = config_.noise_std[0], std1 = config_.noise_std[1];
    const float lo0 = config_.control_min[0], lo1 = config_.control_min[1];
    const float hi0 = config_.control_max[0], hi1 = config_.control_max[1];
    const uint64_t key = config_.seed * 0x9E3779B97F4A7C15ull + step_counter_++;
    const float* in = inputs_;
    const float* ext_noise = noise ? noise_ : nullptr;
    const float* last_plan = last_plan_;
    float* q_batch = q_batch_;
    float* out = outputs_;
    const size_t off_costs = off_costs_, off_rollouts = off_rollouts_, off_plan = off_plan_, off_traj = off_traj_;

    // 1. Rollouts: one work-item per sample
    queue_.parallel_for(sycl::range<1>(B), [=](sycl::id<1> idx) {
        const int b = int(idx[0]);
        const float* wps = in + NX + D * NU;
        float s[NX];
        for (int i = 0; i < NX; ++i) s[i] = in[i];
        float u[NU], u_prev[NU] = {0.f, 0.f};
        float total = 0.f;
        float* q = q_batch + size_t(b) * H * NU;
        for (int t = 0; t < H; ++t) {
            if (t < D) {
                // Already in the delay buffer
                u[0] = in[NX + t * NU];
                u[1] = in[NX + t * NU + 1];
            } else {
                // Warm start: the last plan shifted by one step, its last control repeated
                const int src = t + 1 < H ? t + 1 : H - 1;
                float n0 = 0.f, n1 = 0.f;
                if (b > 0) {  // sample 0 re-evaluates the shifted last plan
                    if (ext_noise) {
                        n0 = ext_noise[(size_t(b) * H + t) * NU];
                        n1 = ext_noise[(size_t(b) * H + t) * NU + 1];
                    } else {
                        normal2(uint32_t(b), uint32_t(t), key, n0, n1);
                        n0 *= std0;
                        n1 *= std1;
                    }
                }
                u[0] = clip(last_plan[src * NU] + n0, lo0, hi0);
                u[1] = clip(last_plan[src * NU + 1] + n1, lo1, hi1);
            }
            q[t * NU] = u[0];
            q[t * NU + 1] = u[1];

            car_step(s, u, p, dt, substeps, motor_pid);
            total += stage_cost(s, u, wps, n_waypoints, w, wm);
            if (t > 0) total += smoothness_cost(u, u_prev, w);
            if (t == H - 1) total += terminal_cost(s, wps, n_waypoints, w);
            u_prev[0] = u[0];
            u_prev[1] = u[1];
            if (b < n_render)
                for (int i = 0; i < NX; ++i) out[off_rollouts + (size_t(b) * H + t) * NX + i] = s[i];
        }
        out[off_costs + b] = total;
    });

    // 2. Weighting and the plan's trajectory: one work-group
    const size_t max_wg = queue_.get_device().get_info<sycl::info::device::max_work_group_size>();
    const size_t wg = std::min<size_t>(256, max_wg);
    queue_.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> weights_local(sycl::range<1>(B), h);
        sycl::local_accessor<float, 1> plan_local(sycl::range<1>(size_t(H) * NU), h);
        float* new_plan = last_plan_;
        h.parallel_for(sycl::nd_range<1>(wg, wg), [=](sycl::nd_item<1> it) {
            const auto g = it.get_group();
            const int lid = int(it.get_local_id(0)), n = int(it.get_local_range(0));
            const float* costs = out + off_costs;

            float m = 3.0e38f;
            for (int b = lid; b < B; b += n) m = sycl::fmin(m, costs[b]);
            const float min_cost = sycl::reduce_over_group(g, m, sycl::minimum<float>());

            float sum = 0.f;
            for (int b = lid; b < B; b += n) {
                const float e = sycl::exp(-(costs[b] - min_cost) / w.temperature);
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
                float s[NX];
                for (int i = 0; i < NX; ++i) s[i] = in[i];
                for (int t = 0; t < H; ++t) {
                    float u[NU] = {plan_local[t * NU], plan_local[t * NU + 1]};
                    car_step(s, u, p, dt, substeps, motor_pid);
                    for (int i = 0; i < NX; ++i) out[off_traj + size_t(t) * NX + i] = s[i];
                }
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
