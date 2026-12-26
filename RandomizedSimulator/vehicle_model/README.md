# Vehicle model: disturbed car and observation model

Batched JAX simulation. Every episode draws one car that differs from the car the controller is told about, and one state estimate that differs
from the true state.

| file | content |
|---|---|
| `model.py` | the car: one 10 ms step (`step`), rollouts (`rollout_batch`). Without disturbances it equals the gym model `ODE:ks_pacejka` |
| `disturbances.py` | draws the parameters of an episode from `../config/disturbances.yaml` |
| `observation.py` | delay, lag, bias, drift, jumps and noise of the state estimate, irregular control period; draws from `../config/observation.yaml` |
| `lidar.py` | lidar scan with latency, motion distortion, range noise, dropouts and outliers (`lidar` group of `observation.yaml`) |
| `simulate.py` | **start here**: simulates n disturbed cars with observations, as command and as function |
| `check.py` | equality with the gym model, speed, size of the effect of every group |

```bash
python -m RandomizedSimulator.vehicle_model.simulate --n 64 --seconds 10 --out episodes.npz --plot episodes.png \
    [--disturbances my_disturbances.yaml] [--observation my_observation.yaml] [--car yokomo1_sysid_car_parameters.yml]
python -m RandomizedSimulator.vehicle_model.check OUT.png [equal|bench|spread|strength]
```
```python
from RandomizedSimulator.vehicle_model import disturbances as D, model as M
car, spec = D.load_car("yokomo1_sysid_car_parameters.yml"), D.load_spec()               # D.load_spec("my_disturbances.yaml")
eps, tolds = D.sample_batch(car, spec, np.random.default_rng(0), 1024, track_points=centerline)
s0 = jax.vmap(M.init_state)(car_states, eps)
final, (states, friction) = M.rollout_batch(eps, s0, commands, keys)                   # commands (n, T, 2), one per 10 ms
```

The control delay is part of the model. Use `CONTROL_DELAY = 0` if you put it into the gym.

## Configure the noise

Every group has `p` (share of the episodes in which it is on; 0 = off) and ranges `[lo, hi]`.

`../config/disturbances.yaml`:

| group | what it models |
|---|---|
| `car_base` | another base car, told to the controller (off: only our car) |
| `car_params` | mass, inertia, center of gravity, tires per axle, servo, limits, resistances, gains |
| `blend` | speed at which the kinematic model hands over to the dynamic one |
| `delay` | actual delay = told delay + offset + slow drift + jitter; steering and throttle separately; lost commands |
| `steering` | constant offset and drift, left/right gain, nonlinear linkage, backlash, servo |
| `command_noise` | servo hunting and motor current ripple: correlated noise on both commands |
| `quantisation` | command resolution |
| `servo_load`, `servo_battery` | servo slower and weaker in corners / with a low battery |
| `drive`, `motor_heat`, `battery` | dead zone, motor lag, back-EMF; less torque when warm; voltage drop (`battery` is off) |
| `friction_drift`, `tyre_warmup`, `friction_patches` | friction over time and place |
| `residual` | unmodelled forces: a small random network, fixed per episode |
| `bumps`, `slope` | floor seams; floor not level (`slope` is off) |
| `command_filter` | low-pass filter on the commands |

`../config/observation.yaml`: `timing`, `pose`, `pose_drift`, `pose_jumps`, `map_offset`, `ekf`, `v_x`, `v_y`, `yaw_rate`, `steering`, `lidar`.

`check ... strength` prints how far a disturbed car is from the told car after 0.5 s, per group: use it to see whether a changed range is still
realistic (the last line gives the same number for the physical car).
