#include "mppi_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace mppi {

ThreadPool::ThreadPool(int n_threads) {
    for (int i = 1; i < n_threads; ++i) workers_.emplace_back([this] { work(); });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    start_cv_.notify_all();
    for (auto& t : workers_) t.join();
}

void ThreadPool::work() {
    unsigned seen = 0;
    for (;;) {
        const std::function<void(int)>* fn;
        int n;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            start_cv_.wait(lock, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
            fn = fn_;
            n = n_;
        }
        for (int i = next_.fetch_add(1); i < n; i = next_.fetch_add(1)) (*fn)(i);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (--busy_ == 0) done_cv_.notify_one();
        }
    }
}

void ThreadPool::parallel_for(int n, const std::function<void(int)>& fn) {
    if (workers_.empty()) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        fn_ = &fn;
        n_ = n;
        next_.store(0);
        busy_ = int(workers_.size());
        ++generation_;
    }
    start_cv_.notify_all();
    for (int i = next_.fetch_add(1); i < n; i = next_.fetch_add(1)) fn(i);
    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock, [&] { return busy_ == 0; });
}

namespace {
int resolve_threads(int n) {
    if (n > 0) return n;
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? int(hw) : 1;
}
}  // namespace

MPPICpu::MPPICpu(int n_threads, const PlannerConfig& config, const CarParams& car_params, const CostWeights& weights,
                 const float* wall_distance, int wall_height, int wall_width, const float wall_meta[5],
                 const float corners[4][2])
    : config_(config), car_params_(car_params), weights_(weights), pool_(resolve_threads(n_threads)) {
    const int B = config_.batch_size, H = config_.horizon;
    if (B < 1 || H < 2 || config_.intermediate_steps < 1) throw std::invalid_argument("MPPICpu: bad config");
    if (config_.delay_steps < 0 || config_.delay_steps >= H) throw std::invalid_argument("MPPICpu: delay_steps");
    config_.n_render = std::min(std::max(config_.n_render, 0), B);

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
    last_plan_.assign(size_t(H) * NU, 0.f);
    q_batch_.assign(size_t(B) * H * NU, 0.f);
    costs_.assign(B, 0.f);
    weights_buf_.assign(B, 0.f);
}

void MPPICpu::reset() { std::fill(last_plan_.begin(), last_plan_.end(), 0.f); }

std::string MPPICpu::device_name() const { return "CPU (" + std::to_string(pool_.size()) + " threads)"; }

void MPPICpu::plan(const float* state, const float* waypoints, int n_waypoints, const float* sent_controls,
                   const float* noise, float* out_plan, float* out_trajectory, float* out_costs,
                   float* out_rollouts) {
    const int B = config_.batch_size, H = config_.horizon;
    if (n_waypoints < 1 || n_waypoints > config_.max_waypoints)
        throw std::invalid_argument("MPPICpu::plan: number of waypoints out of range");

    StepArgs a;
    a.config = config_;
    a.car = car_params_;
    a.weights = weights_;
    a.wall_map = wall_map_;
    a.state = state;
    a.sent_controls = sent_controls;
    a.waypoints = waypoints;
    a.n_waypoints = n_waypoints;
    a.last_plan = last_plan_.data();
    a.noise = noise;
    a.key = step_key(config_.seed, step_counter_++);

    const int n_render = out_rollouts ? config_.n_render : 0;
    float* q_batch = q_batch_.data();
    float* costs = costs_.data();
    pool_.parallel_for(B, [&](int b) {
        float* rollout = b < n_render ? out_rollouts + size_t(b) * H * NX : nullptr;
        costs[b] = rollout_sample(b, a, q_batch + size_t(b) * H * NU, rollout);
    });

    // Softmax weights and the weighted plan
    float min_cost = costs[0];
    for (int b = 1; b < B; ++b) min_cost = std::min(min_cost, costs[b]);
    float total = 0.f;
    for (int b = 0; b < B; ++b) {
        weights_buf_[b] = std::exp(-(costs[b] - min_cost) / weights_.temperature);
        total += weights_buf_[b];
    }
    std::fill(last_plan_.begin(), last_plan_.end(), 0.f);
    for (int b = 0; b < B; ++b) {
        const float w = weights_buf_[b] / total;
        const float* q = q_batch + size_t(b) * H * NU;
        for (int j = 0; j < H * NU; ++j) last_plan_[j] += w * q[j];
    }

    std::memcpy(out_plan, last_plan_.data(), size_t(H) * NU * sizeof(float));
    std::memcpy(out_costs, costs, size_t(B) * sizeof(float));
    plan_trajectory(a, last_plan_.data(), out_trajectory);
}

}  // namespace mppi
