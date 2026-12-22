// MPPI on the CPU with plain C++ threads (no SYCL, no OpenMP): builds with any C++17 compiler, incl. Apple clang.
// The samples are split over a persistent thread pool, each sample runs mppi::rollout_sample.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "mppi_core/mppi.hpp"

namespace mppi {

// Raises the scheduling priority of the calling thread, so the OS is less likely to give its core to another process
// in the middle of a step. worker: a pool thread, which sleeps between steps.
//   macOS: workers get the real-time (time constraint) policy, as audio threads, no privileges needed. The kernel
//          demotes a real-time thread that computes longer than its budget, so it cannot hog a core. Other threads
//          (Python's, which also runs the simulator) only get QoS user-interactive, which macOS may cap for
//          processes started from a terminal.
//   Linux: nice -10, only with root or CAP_SYS_NICE (else nothing changes). Elsewhere: nothing.
void raise_thread_priority(bool worker);

// Runs fn(i) for i in [0, n) on the pool threads and the calling thread. Threads stay alive between calls.
// parallel_for returns as soon as all n items are done: it does not wait for workers that were not scheduled in
// time (another process on their core), those find no work left when they wake up and go back to sleep. Indices
// are claimed from a ticket that also holds the job's generation, so a worker that wakes up late never runs an
// index of a later job with an old job's fn.
class ThreadPool {
public:
    // high_priority: raise_thread_priority() in the workers and, at its first parallel_for, in the calling thread
    explicit ThreadPool(int n_threads, bool high_priority = true);
    ~ThreadPool();
    void parallel_for(int n, const std::function<void(int)>& fn);
    int size() const { return int(workers_.size()) + 1; }

private:
    void work();
    // Claims and runs indices of job `generation` until none are left
    void run_items(uint32_t generation, int n, const std::function<void(int)>& fn);
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable start_cv_, done_cv_;
    const std::function<void(int)>* fn_ = nullptr;
    int n_ = 0;
    uint32_t generation_ = 0;
    std::atomic<uint64_t> ticket_{0};  // generation << 32 | next index
    std::atomic<int> done_{0};         // items of the current job finished
    bool stop_ = false;
    bool high_priority_ = true;
};

// Thread count for n_threads: n if > 0, else hardware threads minus 2 (minus 1 below 8)
int resolve_threads(int n_threads);

class MPPICpu {
public:
    // n_threads <= 0: hardware threads minus 2 (minus 1 below 8), see resolve_threads
    MPPICpu(int n_threads, const PlannerConfig& config, const CarParams& car_params, const CostWeights& weights,
            const float* wall_distance, int wall_height, int wall_width, const float wall_meta[5],
            const float corners[4][2], bool high_priority = true);

    // One MPPI step. sent_controls: (delay_steps, 2), noise: optional (batch_size, horizon, 2) instead of the
    // internal RNG (for tests). Outputs: plan (horizon, 2), plan trajectory (horizon, 10), total cost per
    // sample (batch_size), the first n_render rollouts (n_render, horizon, 10).
    void plan(const float* state, const float* waypoints, int n_waypoints, const float* sent_controls,
              const float* noise, float* out_plan, float* out_trajectory, float* out_costs, float* out_rollouts);

    void reset();  // forget the warm start
    void set_weights(const CostWeights& weights) { weights_ = weights; }
    // Learned correction of the car model for the following plans (null: none). May be called from another thread
    // while plan() runs, which then finishes with the net it started with.
    void set_residual(std::shared_ptr<const ResidualNet> net);
    // (2, RES_NF): residual features of the two steps before the state of the next plan()
    void set_history(const float* features) { std::copy(features, features + 2 * RES_NF, history_); }
    void set_speed_limit(float v) { speed_limit_ = v; }
    void set_uncertainty_weight(float w) { uncertainty_weight_ = w; }  // see StepArgs
    // One control step of the car model alone (no residual) for n states (n, NX) and controls (n, NU)
    void model_steps(int n, const float* states, const float* controls, float* out) const;
    std::string device_name() const;
    const PlannerConfig& config() const { return config_; }

private:
    PlannerConfig config_;
    CarParams car_params_;
    CostWeights weights_;
    std::vector<float> wall_distance_;
    WallMap wall_map_{};
    std::vector<float> last_plan_, q_batch_, costs_, weights_buf_;
    uint64_t step_counter_ = 0;
    std::mutex residual_mutex_;
    std::shared_ptr<const ResidualNet> residual_;
    float history_[2 * RES_NF] = {};
    float speed_limit_ = 1e9f;
    float uncertainty_weight_ = 0.f;
    ThreadPool pool_;
};

}  // namespace mppi
