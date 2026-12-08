// MPPI on the CPU with plain C++ threads (no SYCL, no OpenMP): builds with any C++17 compiler, incl. Apple clang.
// The samples are split over a persistent thread pool, each sample runs mppi::rollout_sample.
#pragma once

#include <atomic>
#include <cstdint>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "mppi_core/mppi.hpp"

namespace mppi {

// Runs fn(i) for i in [0, n) on the pool threads and the calling thread. Threads stay alive between calls.
// parallel_for returns as soon as all n items are done: it does not wait for workers that were not scheduled in
// time (another process on their core), those find no work left when they wake up and go back to sleep. Indices
// are claimed from a ticket that also holds the job's generation, so a worker that wakes up late never runs an
// index of a later job with an old job's fn.
class ThreadPool {
public:
    explicit ThreadPool(int n_threads);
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
};

// Thread count for n_threads: n if > 0, else hardware threads minus 2 (minus 1 below 8)
int resolve_threads(int n_threads);

class MPPICpu {
public:
    // n_threads <= 0: hardware threads minus 2 (minus 1 below 8), see resolve_threads
    MPPICpu(int n_threads, const PlannerConfig& config, const CarParams& car_params, const CostWeights& weights,
            const float* wall_distance, int wall_height, int wall_width, const float wall_meta[5],
            const float corners[4][2]);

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
    std::vector<float> wall_distance_;
    WallMap wall_map_{};
    std::vector<float> last_plan_, q_batch_, costs_, weights_buf_;
    uint64_t step_counter_ = 0;
    ThreadPool pool_;
};

}  // namespace mppi
