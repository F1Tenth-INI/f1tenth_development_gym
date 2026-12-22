#include "mppi_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <pthread/qos.h>
#elif defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace mppi {

void raise_thread_priority(bool worker) {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    if (worker) {
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        const double ticks_per_ms = 1e6 * tb.denom / tb.numer;
        // No period; up to 10 ms of computation within 20 ms before the kernel may preempt or demote the thread
        thread_time_constraint_policy_data_t policy = {0, uint32_t(10 * ticks_per_ms), uint32_t(20 * ticks_per_ms), 1};
        thread_policy_set(pthread_mach_thread_np(pthread_self()), THREAD_TIME_CONSTRAINT_POLICY,
                          reinterpret_cast<thread_policy_t>(&policy), THREAD_TIME_CONSTRAINT_POLICY_COUNT);
    }
#elif defined(__linux__)
    (void)worker;
    setpriority(PRIO_PROCESS, id_t(syscall(SYS_gettid)), -10);  // fails without privileges: then nothing changes
#endif
}

ThreadPool::ThreadPool(int n_threads, bool high_priority) : high_priority_(high_priority) {
    for (int i = 1; i < n_threads; ++i)
        workers_.emplace_back([this] {
            if (high_priority_) raise_thread_priority(true);
            work();
        });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    start_cv_.notify_all();
    for (auto& t : workers_) t.join();
}

void ThreadPool::run_items(uint32_t generation, int n, const std::function<void(int)>& fn) {
    const uint64_t tag = uint64_t(generation) << 32;
    uint64_t t = ticket_.load();
    for (;;) {
        if ((t & ~0xffffffffull) != tag || int(t & 0xffffffffu) >= n) return;  // a later job, or none left
        if (!ticket_.compare_exchange_weak(t, t + 1)) continue;               // t now holds the current ticket
        fn(int(t & 0xffffffffu));
        // The caller returns (and fn dies) only after all n are counted, so fn stays valid while an index is held
        if (done_.fetch_add(1) + 1 == n) {
            { std::lock_guard<std::mutex> lock(mutex_); }  // the caller is either before its check or waiting
            done_cv_.notify_one();
        }
        t = ticket_.load();
    }
}

void ThreadPool::work() {
    uint32_t seen = 0;
    for (;;) {
        const std::function<void(int)>* fn;
        int n;
        uint32_t generation;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            start_cv_.wait(lock, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation = generation_;
            fn = fn_;
            n = n_;
        }
        run_items(generation, n, *fn);  // fn is only called after claiming an index of this generation
    }
}

void ThreadPool::parallel_for(int n, const std::function<void(int)>& fn) {
    if (high_priority_) {
        thread_local bool raised = false;  // the calling thread (Python's), once
        if (!raised) {
            raise_thread_priority(false);
            raised = true;
        }
    }
    if (workers_.empty() || n <= 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    uint32_t generation;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        generation = ++generation_;
        fn_ = &fn;
        n_ = n;
        done_.store(0);
        ticket_.store(uint64_t(generation) << 32);
    }
    start_cv_.notify_all();
    run_items(generation, n, fn);
    if (done_.load() == n) return;
    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock, [&] { return done_.load() == n; });
}

// Default: leave cores free for the Python thread that calls plan(), the renderer and other processes. Using all
// of them makes a step wait whenever the OS hands a worker's core to someone else mid-sample.
int resolve_threads(int n) {
    if (n > 0) return n;
    const int hw = int(std::thread::hardware_concurrency());
    if (hw <= 0) return 1;
    return hw >= 8 ? hw - 2 : std::max(hw - 1, 1);
}

MPPICpu::MPPICpu(int n_threads, const PlannerConfig& config, const CarParams& car_params, const CostWeights& weights,
                 const float* wall_distance, int wall_height, int wall_width, const float wall_meta[5],
                 const float corners[4][2], bool high_priority)
    : config_(config), car_params_(car_params), weights_(weights), pool_(resolve_threads(n_threads), high_priority) {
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

void MPPICpu::set_residual(std::shared_ptr<const ResidualNet> net) {
    std::lock_guard<std::mutex> lock(residual_mutex_);
    residual_ = std::move(net);
}

void MPPICpu::model_steps(int n, const float* states, const float* controls, float* out) const {
    std::copy(states, states + size_t(n) * NX, out);
    for (int i = 0; i < n; ++i)
        car_step(out + size_t(i) * NX, controls + size_t(i) * NU, car_params_, config_.dt, config_.intermediate_steps,
                 config_.motor_pid);
}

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
    std::shared_ptr<const ResidualNet> net;  // stays alive for this step
    {
        std::lock_guard<std::mutex> lock(residual_mutex_);
        net = residual_;
    }
    a.residual = net.get();
    a.history = history_;
    a.speed_limit = speed_limit_;
    a.uncertainty_weight = uncertainty_weight_;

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
