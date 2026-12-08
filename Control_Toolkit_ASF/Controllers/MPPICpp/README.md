# mppi-cpp: MPPI Lite in C++

MPPI Lite (same sampling, `ODE:pacejka` car model, costs and weighting as `mppi-lite-jax`) in C++, with two
backends:

| Backend | Runs on | Needs |
|---|---|---|
| `cpu` | any CPU: macOS (Apple Silicon or Intel), Linux, the car | a C++17 compiler (Xcode command line tools, gcc, clang) |
| `sycl` | Intel GPUs (e.g. integrated Arc of Core Ultra), or the CPU | Intel oneAPI DPC++ (`icpx`), Linux/Windows |

## Build

Once, in the gym's Python environment: `pip install nanobind` (and CMake: `brew install cmake` or `pip install cmake`).

```bash
Control_Toolkit_ASF/Controllers/MPPICpp/build.sh                 # cpu backend
source /opt/intel/oneapi/setvars.sh                              # sycl backend:
Control_Toolkit_ASF/Controllers/MPPICpp/build.sh sycl            #   JIT for the GPU at the first run
Control_Toolkit_ASF/Controllers/MPPICpp/build.sh sycl arl-h      #   or ahead-of-time for Arc 140T
```

This puts `mppi_cpu_ext*.so` / `mppi_sycl_ext*.so` next to `mppi_cpp_planner.py`.

## Run

```bash
python run.py --CONTROLLER mppi-cpp                              # sycl if built and loadable, else cpu
python run.py --CONTROLLER mppi-cpp --MPPI_CPP_BACKEND cpu --MPPI_CPP_THREADS 4
python run.py --CONTROLLER mppi-cpp --MPPI_CPP_BACKEND sycl --MPPI_CPP_DEVICE gpu   # after setvars.sh
```

On a 4-core cloud CPU (Linux): cpu backend ~2 ms per control step, sycl backend on the CPU (OpenCL) ~0.8 ms
(it vectorizes over samples), `mppi-lite-jax` ~7 ms. Same lap times. On an 8-core/16-thread i9 (macOS) the cpu
backend takes ~1.2 ms.

The cpu backend uses all hardware threads minus 2 by default (minus 1 below 8 threads). A control step ends only when
every sample is done, so a worker whose core the OS gives to another process mid-sample delays the step by a
scheduler time slice (10-60 ms seen on macOS). Leaving cores free for the sim, the renderer and the browser avoids
most of that. The pool also does not wait for workers that wake up late: they find no samples left.

## Layout

| File | |
|---|---|
| `cpp/mppi_core/car_model.hpp` | Car model, port of `dynamic_model_pacejka_jax` (`ODE:pacejka`) |
| `cpp/mppi_core/cost.hpp` | Stage, terminal and smoothness costs, wall map, port of `shared_cost_jax.py` |
| `cpp/mppi_core/rng.hpp` | Counter-based RNG (Philox): every sample draws its own noise, no shared state |
| `cpp/mppi_core/mppi.hpp` | One sample's rollout and cost, and the plan's trajectory: shared by both backends |
| `cpp/mppi_cpu.cpp` | cpu backend: samples on a persistent thread pool, weighting on the calling thread |
| `cpp/mppi_sycl.cpp` | sycl backend: 2 kernels per control step (rollouts, then weighting + plan trajectory) |
| `cpp/bindings.cpp` | Python module (nanobind), compiled once per backend |
| `mppi_cpp_planner.py` | The controller used by `planner_factory.py` |

`mppi_core` is plain C++ templated on the scalar type. It can be instantiated with dual numbers to check
gradients for a later RPGD port. Not ported: the optional Savitzky-Golay plan filter of the JAX planner (off by
default there).

## Tests

`MPPICppPlanner.plan(state, waypoints, noise=...)` takes external noise. With the JAX planner's noise, plan,
trajectories and costs of both backends match `process_observation_jax` to ~1e-5 (float32 summation order).
