# mppi-cpp / rpgd-cpp: MPPI Lite and RPGD Lite in C++

MPPI Lite (same sampling, `ODE:pacejka` car model, costs and weighting as `mppi-lite-jax`) in C++, with two
backends:

| Backend | Runs on | Needs |
|---|---|---|
| `cpu` | any CPU: macOS (Apple Silicon or Intel), Linux, the car | a C++17 compiler (Xcode command line tools, gcc, clang) |
| `sycl` | Intel GPUs (e.g. integrated Arc of Core Ultra), or the CPU | Intel oneAPI DPC++ (`icpx`), Linux/Windows |

The cpu module also has `rpgd-cpp`, a port of `rpgd-lite-jax` (see [RPGD](#rpgd-cpp) below).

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

Not ported: the JAX planner's offline-trained residual car model (`MODEL_TYPE = 'residual'`, off by default; for a residual learned while driving see below) and the 4-substep rendering of the best
plan's trajectory (rpgd-cpp draws the 1-substep trajectory that the cost uses).

## Learned residual (mppi-cpp, cpu backend)

`MPPI_CPP_RESIDUAL = 'mlp'` learns the error of the controller's car model while driving and adds it to every step of
every rollout: next state = car model + MLP(last 3 states and controls). Default None: plain mppi-cpp, bit-identical.

```bash
# simulated car with mu 0.61, controller that believes in 0.9
python run.py --CONTROLLER mppi-cpp --MPPI_CPP_RESIDUAL mlp --FRICTION_FOR_CONTROLLER 0.9 --MAX_SIM_FREQUENCY 25 \
    --MPPI_CPP_RESIDUAL_SPEED_RAMP "(2.0,0.5,6.0)" --MPPI_CPP_RESIDUAL_SAVE_FILE ExperimentRecordings/residual.pt
```

- Training runs in a background thread in real time, so the simulation must too (`MAX_SIM_FREQUENCY` 25). First fit
  after 150 transitions (6 s), then every 100 new ones (4 s), on the last `MPPI_CPP_RESIDUAL_MEMORY` (20000, 13 min)
  transitions. A fit is 5000 steps with decaying learning rate, 2 to 3 s on one core, and continues the last network.
- `MPPI_CPP_RESIDUAL_SMOOTHING` (default True): the stored states are smoothed with the measurements before and after
  them (extended Kalman filter forward, then backward; noise levels estimated from the data). Needed with state noise.
- `MPPI_CPP_RESIDUAL_SPEED_RAMP` `(start, step, end)`: speed limit until the first fit, raised with every fit, gone from
  `end` on. It counts fits, it does not check how good they are.
- `MPPI_CPP_RESIDUAL_UNCERTAINTY_WEIGHT` (default 300, 0: off): rollouts pay `weight * (uncertainty - 1)` per step where
  the uncertainty is above 1, so MPPI avoids what the network has hardly seen. The uncertainty is that of a Bayesian
  linear regression on the network's last layer, `sqrt(phi^T (Phi^T Phi + I)^-1 phi)` with phi the last hidden layer,
  scaled to 1 at the 90 % quantile of the training data. It measures missing data, not noise. The penalty fades in
  between 2500 and 5000 transitions (100 to 200 s): before, nearly everything is unfamiliar and the car would not drive.
- `MPPI_CPP_RESIDUAL_SAVE_FILE` / `_LOAD_FILE`: network and training data. Loading continues the training and is
  refused for another controller car model.
- The correction fades out between 1 and 0.5 m/s; slower driving is not used for training.

RCA1, 80 s runs with resets, speed ramp, smoothing. Mismatch "grip": mu 0.9 instead of 0.61; "all": also the tire
curves, inertia, mass and servo of the old `yokomo1` parameters. State noise: uniform +-0.05.

| controller's car model | flying lap, no noise | noise | resets per minute, no noise | noise |
|---|---|---|---|---|
| exact | 20.4 s | 20.6 s | 0 | 0.3 |
| grip, no residual | no lap | no lap | 9.8 | 10.1 |
| grip + residual, 80 s after a restart from the file | 20.7 s | 22.4 s | 0.8 | 1.1 |
| all, no residual | no lap | no lap | 9.8 | 12.0 |
| all + residual, 80 s after a restart from the file | 25.0 s | 22.3 s | 0.8 | 0.8 |

(These were measured with a shorter training: 2000 steps on the last 2000 transitions. 4 runs without residual, 2 with it: 1 to 3 flying laps per residual entry, so these are rough.) A control step takes
5.5 ms instead of 2.7 ms with 2 threads.

A much larger mismatch: `CONTROLLER_CAR_PARAMETER_FILE = 'mismatch_car_parameters.yml'` (friction, acceleration, braking
and steering limits, motor power, servo speed, mass, inertia, tires; the simulated car stays `sim1`). RCA1, 3 runs each:

| | flying lap median (best), no noise | noise | resets per minute, no noise | noise |
|---|---|---|---|---|
| no residual | no lap | no lap | 5 to 6 | 5 to 6 |
| residual, no uncertainty penalty, after 200 to 400 s of driving | 21.3 s (20.3) | 23.2 s (21.4) | 2.0 | 2.4 |
| ... after 600 to 800 s | 21.7 s (20.9) | 21.4 s (20.8) | 2.0 | 1.6 |
| residual with uncertainty penalty, after 200 to 400 s | 20.8 s (20.2) | 21.9 s (20.9) | 0.6 | 2.0 |
| ... after 600 to 800 s | 20.8 s (20.2) | 21.2 s (20.6) | 0.4 | 0.7 |

Without the penalty, about half of the late crashes are in one corner, at the end of the fast straight: hard braking from
high speed is under 1 % of the training data and predicted badly. With it, 1 of 37. During the first 200 s the car crashes
about 3 times per minute either way. A control step with the penalty takes about 6.6 ms (2 threads).

## Layout

| File | |
|---|---|
| `cpp/mppi_core/car_model.hpp` | Car model, port of `dynamic_model_pacejka_jax` (`ODE:pacejka`) |
| `cpp/mppi_core/cost.hpp` | Stage, terminal and smoothness costs, wall map, port of `shared_cost_jax.py` |
| `cpp/mppi_core/residual.hpp` | Learned residual: the MLP and the corrected car step |
| `cpp/mppi_core/rng.hpp` | Counter-based RNG (Philox): every sample draws its own noise, no shared state |
| `cpp/mppi_core/mppi.hpp` | One sample's rollout and cost, and the plan's trajectory: shared by both backends |
| `cpp/mppi_core/ad.hpp` | Reverse-mode automatic differentiation (tape) for the templated car model and cost |
| `cpp/mppi_core/rpgd.hpp` | RPGD: one plan's cost, its gradient, the Adam steps |
| `cpp/mppi_cpu.cpp` | cpu backend: samples on a persistent thread pool, weighting on the calling thread |
| `cpp/mppi_sycl.cpp` | sycl backend: 2 kernels per control step (rollouts, then weighting + plan trajectory) |
| `cpp/rpgd_cpu.cpp` | rpgd-cpp: plans on the thread pool (cpu module only) |
| `cpp/bindings.cpp` | Python module (nanobind), compiled once per backend |
| `mppi_cpp_planner.py` | The mppi-cpp controller used by `planner_factory.py` |
| `residual_learner.py` | Learned residual: training data, MLP, trainer thread, file |
| `residual_smoother.py` | Smooths the noisy training states |
| `rpgd_cpp_planner.py` | The rpgd-cpp controller |

`mppi_core` is plain C++ templated on the scalar type: `float` for MPPI, `Var` (ad.hpp) for RPGD gradients.
Not ported: the optional Savitzky-Golay plan filter of the JAX planner (off by default there).

## Tests

`MPPICppPlanner.plan(state, waypoints, noise=...)` takes external noise. With the JAX planner's noise, plan,
trajectories and costs of both backends match `process_observation_jax` to ~1e-5 (float32 summation order).

`RPGDCppPlanner.rpgd.cost_and_grad(state, waypoints, plan, grad)` gives one plan's cost and gradient, to compare
with `jax.value_and_grad` of the JAX planner's cost; `RPGDCppPlanner.optimize(state, waypoints, plans)` runs the
gradient steps from the planner's Adam state, to compare with `rpgd_process_observation_jax`.
