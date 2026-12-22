# mppi-cpp / rpgd-cpp: MPPI Lite and RPGD Lite in C++

MPPI Lite (same sampling, `ODE:pacejka` car model, costs and weighting as `mppi-lite-jax`) in C++, with two
backends:

| Backend | Runs on | Needs |
|---|---|---|
| `cpu` | any CPU: macOS (Apple Silicon or Intel), Linux, the car | a C++17 compiler (Xcode command line tools, gcc, clang) |
| `sycl` | Intel GPUs (e.g. integrated Arc of Core Ultra), or the CPU | Intel oneAPI DPC++ (`icpx`), Linux/Windows |

The cpu module also has `rpgd-cpp`, a port of `rpgd-lite-jax` (see [RPGD](#rpgd-cpp) below), and
`mppi-dual-agent`, one MPPI over ego + opponent (see [mppi-dual-agent](#mppi-dual-agent)).

## Build

Automatic: `mppi-cpp` and `rpgd-cpp` compile the module on start if it is missing or older than any file in `cpp/`,
`CMakeLists.txt` or `build.sh` (e.g. after a `git pull`), with `build.sh` and the running Python (`autobuild.py`).
The first build takes up to a minute, later ones only recompile what changed. It needs `nanobind` and `cmake`
(in `requirements.txt`) and a C++17 compiler. The sycl module is only built automatically if oneAPI's `icpx` is on
the PATH; an outdated sycl module is otherwise skipped and the cpu one used. `--MPPI_CPP_AUTO_BUILD False` turns this
off: then an outdated module is not loaded (its Python interface may not match anymore).

By hand, once in the gym's Python environment: `pip install nanobind` (and CMake: `brew install cmake` or `pip install cmake`).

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
python run.py --CONTROLLER rpgd-cpp                              # cpu module, MPPI_CPP_THREADS applies too
```

On a 4-core cloud CPU (Linux): cpu backend ~2 ms per control step, sycl backend on the CPU (OpenCL) ~0.8 ms
(it vectorizes over samples), `mppi-lite-jax` ~7 ms. Same lap times. On an 8-core/16-thread i9 (macOS) the cpu
backend takes ~1.2 ms.

The cpu backend uses all hardware threads minus 2 by default (minus 1 below 8 threads). A control step ends only when
every sample is done, so a worker whose core the OS gives to another process mid-sample delays the step by a
scheduler time slice (10-60 ms seen on macOS). Leaving cores free for the sim, the renderer and the browser avoids
most of that. The pool also does not wait for workers that wake up late: they find no samples left.

`MPPI_CPP_HIGH_PRIORITY` (default True) raises the priority of the pool threads, for both mppi-cpp and rpgd-cpp:
- macOS: the workers use the real-time (time constraint) thread policy, like audio threads. No sudo needed; the
  kernel demotes a real-time thread that computes longer than its budget (10 ms), so it cannot take over a core.
  The Python thread, which also runs the simulator, only gets QoS user-interactive.
- Linux (the car): nice -10 per thread, which needs root or CAP_SYS_NICE; without it nothing changes.

With all 16 hardware threads of an i9 busy with other processes, rpgd-cpp went from ~4.5 ms average and up to
50-90 ms spikes to ~2.5-3 ms and mostly < 11 ms; the remaining spikes come from the Python thread.

## rpgd-cpp

Port of `rpgd-lite-jax` (`MPPILite/rpgd_jax_planner.py`): same population (8 plans of 40 steps, 4 elites,
resampling every 5 steps, time shift), same 10 Adam steps per control step (gradient clipped to +-5, learning rate
0.01, controls clipped to [-0.4, 0.4] x [-10, 10]), same car model (1 Euler step per 0.04 s) and cost with the RPGD
weights.

- The gradient of each plan's total cost comes from reverse-mode automatic differentiation (`mppi_core/ad.hpp`): the
  same templated car model and cost code as MPPI, run with a `Var` type that records each operation on a tape, then
  one backward pass. Its conventions follow JAX: `stop_gradient` on the rolling and cornering resistance
  (`detach`), half the gradient to each side at `clip` / `min` / `max` ties, the branch taken for `where`.
- The plans are optimized in parallel, one thread pool task per plan (its 10 Adam steps and the final cost).
  More threads than plans are not used.
- The population management (elites, time shift, resampling, Adam state shifts, warm start) is the JAX planner's
  code in numpy, in `rpgd_cpp_planner.py`. The random numbers differ (numpy instead of `jax.random`), so the two
  planners only match for the same input plans.

Compared to JAX, for identical inputs (12 track positions x 8 plans, RCA1): costs match to ~6e-7 relative,
gradients to ~7e-5 relative; after the 10 Adam steps the plans differ by < 1e-5 (float32 summation order). Also
in 2400 plans from hard states (at the track edge, sliding, steering at its limit, nearly stopped) only 5 gradients
differ by more than 1e-3 relative: float rounding there flips a branch (e.g. `v_x < v_min`) in one of the two.

On an 8-core/16-thread i9 (macOS): the optimization takes ~1.1 ms in C++ vs ~14 ms in JAX; a full control step
~1.5 ms vs ~21 ms (the JAX planner also rolls out all plans again for rendering). One cost + gradient of a
40-step plan takes ~75 us, so the time is the 10 sequential gradient steps of one plan.

In the sim (RCA1, `--CONTROL_DELAY 0.08`, 1500 steps from random starts) both drive ~22-23 s laps and both
sometimes hit a wall: rpgd-cpp in 4 of 12 runs, rpgd-lite-jax in 3 of 12. That is RPGD Lite itself, not the port.

### Smoothness (differs from rpgd-lite-jax)

Measured as the mean change of the steering command per 40 ms step (RCA1, 1500 steps), rpgd-lite-jax and the
plain port jitter by ~0.07-0.08 rad (mppi-cpp ~0.12 rad, with the steering range +-0.4 rad). Two changes:

- `angular_smoothness` 3000 instead of 1 (`translational_smoothness` 0.2 instead of 0.01). The cost is
  `w * sum((d steer)^2)` over the horizon: steering changes of a few 0.01 rad square to ~1e-3, so the term is worth
  ~0.1 w against plan costs in the hundreds to thousands. It starts to matter around w = 100.
- `fix_sent_controls=True`: the first `delay_steps` controls of each plan (`CONTROL_DELAY / 0.04`) are the
  controls already sent and still in the delay, not free variables. The plan then starts where the car really is,
  and the smoothness cost also covers the jump from the last sent control. The elites are shifted by 1 step per
  control step (`shift_steps`, rpgd-lite-jax: 2).

| | steering jitter | flying lap | crashes (6 random starts) |
|---|---|---|---|
| port as rpgd-lite-jax, `angular_smoothness` 1 | ~0.07 rad | ~21.4 s | 4 of 12 runs (JAX: 3 of 12) |
| `angular_smoothness` 1000 | 0.029 | 21.4 s | 0 |
| + `fix_sent_controls`, shift 1 | 0.015 | 21.1 s | 1 |
| + `angular_smoothness` 3000 (default) | 0.011 | 21.4 s | 0 |

10000 with the fix is smoother still (0.008) but tracks the raceline worse (up to ~1 m off, ~0.4 s slower per lap).
`RPGDCppPlanner(fix_sent_controls=False, shift_steps=2)` with the JAX weights gives rpgd-lite-jax's behaviour.

### mppi-cpp: smooth sampling noise

With independent sampling noise at every step (white, as mppi-lite-jax) the smoothness weight cannot be raised:
each step-to-step change of the noise has variance 2 * 0.1^2, so a noisy sample's smoothness cost is about
`angular_smoothness * 0.66` over the horizon. Against the temperature of 3, already 200 gives every noisy sample a
weight of ~exp(-40): only the unperturbed previous plan counts, the plan freezes and the car does not complete a lap.

So mppi-cpp samples smooth noise (`noise_knot_spacing`, default 4): independent values only every 4 steps of the free
part of the horizon, linearly interpolated in between. 1 is the old white noise, bit-identical to before (so
`plan(noise=...)` still matches mppi-lite-jax). RCA1, 4 random starts each, batch 1024:

| noise | `angular_smoothness` | steering jitter | crashes | flying lap |
|---|---|---|---|---|
| white | 1 | 0.099 rad | 0 of 4 | 22.2 s |
| knots every 4 (default) | 100 (default) | 0.028 | 0 of 4 | 22.5 s |
| knots every 4 | 200 | 0.025 | 1 of 4 | 22.4 s |
| knots every 3 | 200 | 0.026 | 4 of 4 | 21.9 s |
| white | 200 | ~0 (frozen) | no lap | - |

Not ported: the residual car model (`MODEL_TYPE = 'residual'`, off by default) and the 4-substep rendering of the best
plan's trajectory (rpgd-cpp draws the 1-substep trajectory that the cost uses).

## mppi-dual-agent

One MPPI over the joint system of the ego (driver 0) and one opponent (driver 1): MPC state = both car states
(2 x 10), MPC output = both cars' controls `[ego steer, ego accel, opp steer, opp accel]`. Same car model, single-car
cost and smooth sampling noise as mppi-cpp; each car has its own car parameters, control limits, noise and cost
weights. Cpu module only.

```bash
python run.py --CONTROLLER mppi-dual-agent --NUMBER_OF_OPPONENTS 1 --OPPONENTS_CONTROLLER mppi-dual-agent \
    --OPPONENT_CAR_PARAMETER_FILE ini2_car_parameters.yml \
    --MPPI_DUAL_OPPONENT_COST_WEIGHTS "{'progress': 0.0, 'speed': 5.0, 'speed_factor': 0.5, 'terminal_speed_factor': 0.5}"
```

Both drivers' planners share one solver: whichever is called first in a control step solves, the other gets the same
result, and each applies its own car's controls. With another `OPPONENTS_CONTROLLER` the opponent drives itself and
the joint plan is only the ego's interaction-aware prediction of it. Sim only: the planner reads both cars' states
from the observation's `env_state`.

- **Car models**: ego `CONTROLLER_CAR_PARAMETER_FILE`; opponent `MPPI_DUAL_OPPONENT_CAR_PARAMETER_FILE`, else
  `OPPONENT_CAR_PARAMETER_FILE` (the file the sim uses for the opponent), else `CONTROLLER_CAR_PARAMETER_FILE`.
  Each car's size also sets its wall-cost corners and its collision body.
- **Cost per joint sample**: ego cost + opponent cost (mppi-cpp's `stage_cost` / `terminal_cost` /
  `smoothness_cost`, each with its own weights: `MPPI_DUAL_EGO_COST_WEIGHTS` / `MPPI_DUAL_OPPONENT_COST_WEIGHTS`
  override `DEFAULT_COST_WEIGHTS`) + car-car collision cost (`MPPI_DUAL_JOINT_WEIGHTS` overrides
  `DEFAULT_JOINT_WEIGHTS`): each body is 3 circles along its length, the clearance is the smallest gap between the
  two cars' circles, cost `car_proximity * relu(car_margin - clearance)^2` plus `car_crash` per step with
  clearance < `car_crash_margin` (as the wall terms). `OPPONENTS_VEL_FACTOR` is not used.
- **Weighting** (`MPPI_DUAL_WEIGHTING`):
  - `per_car` (default): car i's controls are averaged with weights `exp(-(cost_i + collision) / temperature)`.
    Cars further apart than the margin (over the whole horizon of every sample) are each exactly mppi-cpp; close
    together each car plans against the other's sampled plans with the shared collision cost.
  - `joint`: one softmax over the sum of all three for both cars (the centralized optimum of the sum). Each sample
    perturbs both cars, so the other car's cost adds noise to a car's weights: on RCA2 the ego stalled twice in
    2000 steps (reset as stuck) with no other car near; `per_car` drove the same run without a reset.

RCA2, 2000 steps (`--SURFACE_FRICTION 0.75`, CI start), batch 1024:

| | resets | car-car contact | laps |
|---|---|---|---|
| both sim1, same weights, `per_car` | 0 | none (closest 2.2 m) | 19.7-20.8 s |
| both sim1, same weights, `joint` | 2 (ego stuck) | none | 22.5-28 s |
| opponent ini2 at half speed, `per_car` | 1 (ego off track at 12 m/s, opponent 26 m away) | none (closest 0.21 m), ego overtakes | ego 20.1-20.7 s |
| same, collision cost off | ego rams the opponent at ~13 s, every episode | | none |

With the opponent's noise set to zero and the cars apart, the ego plan matches `mppi-cpp` for the same noise to
~3e-7 (`DualAgentSolver.plan(state, waypoints, noise=...)`). One joint solve: 1.2 ms on 30 threads, 5.2 ms on 4
threads (mppi-cpp batch 512 on 4 threads: ~2 ms).

## Layout

| File | |
|---|---|
| `cpp/mppi_core/car_model.hpp` | Car model, port of `dynamic_model_pacejka_jax` (`ODE:pacejka`) |
| `cpp/mppi_core/cost.hpp` | Stage, terminal and smoothness costs, wall map, port of `shared_cost_jax.py` |
| `cpp/mppi_core/rng.hpp` | Counter-based RNG (Philox): every sample draws its own noise, no shared state |
| `cpp/mppi_core/mppi.hpp` | One sample's rollout and cost, and the plan's trajectory: shared by both backends |
| `cpp/mppi_core/ad.hpp` | Reverse-mode automatic differentiation (tape) for the templated car model and cost |
| `cpp/mppi_core/rpgd.hpp` | RPGD: one plan's cost, its gradient, the Adam steps |
| `cpp/mppi_core/dual.hpp` | mppi-dual-agent: joint rollout of two cars, car-car collision cost |
| `cpp/mppi_cpu.cpp` | cpu backend: samples on a persistent thread pool, weighting on the calling thread |
| `cpp/mppi_sycl.cpp` | sycl backend: 2 kernels per control step (rollouts, then weighting + plan trajectory) |
| `cpp/rpgd_cpu.cpp` | rpgd-cpp: plans on the thread pool (cpu module only) |
| `cpp/mppi_dual_cpu.cpp` | mppi-dual-agent: joint samples on the thread pool, per-car or joint weighting (cpu module only) |
| `cpp/bindings.cpp` | Python module (nanobind), compiled once per backend |
| `mppi_cpp_planner.py` | The mppi-cpp controller used by `planner_factory.py` |
| `rpgd_cpp_planner.py` | The rpgd-cpp controller |
| `mppi_dual_agent_planner.py` | The mppi-dual-agent controller (shared joint solver for both drivers) |

`mppi_core` is plain C++ templated on the scalar type: `float` for MPPI, `Var` (ad.hpp) for RPGD gradients.
Not ported: the optional Savitzky-Golay plan filter of the JAX planner (off by default there).

## Tests

`MPPICppPlanner.plan(state, waypoints, noise=...)` takes external noise. With the JAX planner's noise, plan,
trajectories and costs of both backends match `process_observation_jax` to ~1e-5 (float32 summation order).

`RPGDCppPlanner.rpgd.cost_and_grad(state, waypoints, plan, grad)` gives one plan's cost and gradient, to compare
with `jax.value_and_grad` of the JAX planner's cost; `RPGDCppPlanner.optimize(state, waypoints, plans)` runs the
gradient steps from the planner's Adam state, to compare with `rpgd_process_observation_jax`.
