# mppi-sycl: MPPI Lite in C++/SYCL

MPPI Lite (same sampling, `ODE:pacejka` car model, costs and weighting as `mppi-lite-jax`) written in C++ with
SYCL, for Intel GPUs such as the integrated Arc of Core Ultra laptops. It also runs on the CPU.

## Build

Needs the Intel oneAPI DPC++ compiler (`icpx`), CMake and `nanobind` in the gym's Python environment.

```bash
source /opt/intel/oneapi/setvars.sh          # wherever oneAPI is installed
pip install nanobind
Control_Toolkit_ASF/Controllers/MPPISycl/build.sh          # or: build.sh arl-h (ahead-of-time for Arc 140T)
```

This puts `mppi_sycl_ext*.so` next to `mppi_sycl_planner.py`. Without the ahead-of-time device, the GPU driver
compiles the kernels at the first run.

## Run

```bash
source /opt/intel/oneapi/setvars.sh          # the module needs the SYCL runtime
python run.py --CONTROLLER mppi-sycl                     # default device (prefers a GPU)
python run.py --CONTROLLER mppi-sycl --MPPI_SYCL_DEVICE cpu
```

On a 4-core cloud CPU (OpenCL CPU device): 0.6-1 ms per control step (mppi-lite-jax: ~7 ms), same lap times.

## Layout

| File | |
|---|---|
| `cpp/mppi_core/car_model.hpp` | Car model, port of `dynamic_model_pacejka_jax` (`ODE:pacejka`) |
| `cpp/mppi_core/cost.hpp` | Stage, terminal and smoothness costs, wall map, port of `shared_cost_jax.py` |
| `cpp/mppi_core/rng.hpp` | Counter-based RNG (Philox), so every work-item draws its own noise |
| `cpp/mppi_sycl.cpp` | The planner: 2 kernels per control step (see below) |
| `cpp/bindings.cpp` | Python module (nanobind) |
| `mppi_sycl_planner.py` | The controller used by `planner_factory.py` |

`mppi_core` is plain C++ templated on the scalar type, without SYCL. It compiles for the host too (tests) and
can be instantiated with dual numbers to check gradients for a later RPGD port.

One control step:
1. **Rollouts**: one work-item per sample draws its noise, simulates the car over the horizon and sums its cost,
   all in registers.
2. **Weighting**: one work-group computes the softmax weights, the weighted plan (also the next warm start) and
   the plan's trajectory.

Inputs go to the device in one copy, results come back in one copy. Not ported: the optional Savitzky-Golay plan
filter of the JAX planner (off by default there).

## Tests

`plan(state, waypoints, noise=...)` takes external noise. With the JAX planner's noise, plan, trajectories and
costs match `process_observation_jax` to ~1e-5 (float32 summation order).
