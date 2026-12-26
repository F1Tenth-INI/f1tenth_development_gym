"""Observation model: what the car stack's state estimate looks like, given the true state.

The real car (INI gym through the ROS1 gym_bridge, ForzaETH-style stack) reports the gym's 10-entry car state:
- pose x, y, yaw from lidar localisation (SLAM map + scan matching / particle filter): delayed, jittery, slowly
  biased in places, occasionally jumping;
- v_x, v_y, yaw rate from an EKF of the motor controller's wheel speed and the IMU gyro: delayed, low-passed, scaled,
  biased;
- steering angle: the echo of the command sent some control steps ago (not measured);
- slip angle: derived (the logged column is garbage), here from the observed v_y / v_x;
- the control loop's real period differs from the nominal 40 ms (recordings: 36.5 ms per logged step in 2025).

Everything is per episode, sampled from RandomizedSimulator/config/observation.yaml (`sample`), in the units noted there; a
group that is off takes its neutral value (exact, undelayed observation). ``ep["on_<group>"]`` records which groups
are on.

JAX use, per car (vmap outside):
    os = init(op, car_state)                      # episode start
    os = push(os, car_state)                      # after every world step (0.01 s): true-state history
    obs, os = observe(op, os, issued, key)        # once per control step; issued = steering command of the last step
    n = substeps(op, key)                         # world steps of this control period (clock error), <= MAX_SUB
"""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

DT = 0.01                 # world step [s]
HIST = 40                 # true-state history [world steps]: delays up to 0.39 s
ECHO = 6                  # issued commands kept for the steering echo [control steps]
MAX_SUB = 6               # most world steps in one control period
NOMINAL_PERIOD = 0.04
R_, VX, VY, TH, TC, TS, X, Y, SL, ST = range(10)
DEFAULT_SPEC = Path(__file__).resolve().parents[1] / "config" / "observation.yaml"

NEUTRAL = {
    "period_scale": 1.0, "period_jitter": 0.0, "stale": 0.0,
    "pose_delay": 0.0, "pose_xy_std": 0.0, "pose_yaw_std": 0.0, "pose_speed_gain": 0.0, "pose_xy_speed": 0.0,
    "tail_dof": 1000.0, "frame_offset": 0.0, "vy_cog": 0.0,
    "drift_along": 0.0, "drift_lateral": 0.0, "drift_yaw": 0.0, "drift_tau": 1.0,
    "jump_rate": 0.0, "jump_size": 0.0, "jump_yaw": 0.0, "jump_tau": 0.3,
    "map_dx": 0.0, "map_dy": 0.0, "map_dyaw": 0.0,
    "ekf_delay": 0.0, "ekf_tau": 0.0,
    "vx_scale": 1.0, "vx_offset": 0.0, "vx_std": 0.0, "vx_std_speed": 0.0, "vx_slip_gain": 0.0, "vx_deadband": 0.0,
    "vx_pose": 0.0, "vx_pose_tau": 0.06, "vx_zero_sub": 0.0,
    "vy_gain": 1.0, "vy_bias": 0.0, "vy_std": 0.0, "vy_pose": 0.0, "vy_tau": 0.195,
    "r_delay": 0.0, "r_scale": 1.0, "r_bias": 0.0, "r_drift": 0.0, "r_drift_tau": 60.0, "r_std": 0.0, "r_vib": 0.0, "r_noise_tau": 0.0,
    "steer_echo": 0.0, "steer_gain": 1.0, "steer_tau": 0.0, "steer_true": 1.0, "steer_rate": 1000.0,
}
from . import lidar as _LIDAR  # noqa: E402
NEUTRAL.update(_LIDAR.NEUTRAL)     # lidar parameters (vehicle_model/lidar.py), the scan itself is simulated there
GROUPS = ["timing", "pose", "pose_drift", "pose_jumps", "map_offset", "ekf", "v_x", "v_y", "yaw_rate", "steering",
          "lidar"]


def load_spec(path=DEFAULT_SPEC):
    return yaml.safe_load(open(path, encoding="utf-8"))


def _draw(rng, r, log=False):
    lo, hi = float(r[0]), float(r[1])
    if log:
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return float(rng.uniform(lo, hi))


def sample(spec, rng):
    """One episode's observation parameters (flat dict of floats) with on_<group> flags."""
    g = spec["groups"]
    op = dict(NEUTRAL)
    on = {}
    for name in GROUPS:
        on[name] = name in g and rng.uniform() < g[name].get("p", 1.0)
    for name in GROUPS:
        if not on[name]:
            continue
        c = g[name]
        for key, r in c.items():
            if key in ("p", "log"):
                continue
            log = key in c.get("log", [])
            if name == "steering" and key == "echo_steps":
                op["steer_echo"] = float(rng.integers(int(r[0]), int(r[1]) + 1))
                continue
            op[_KEY.get((name, key), key)] = _draw(rng, r, log)
        if name == "steering":
            op["steer_true"] = 0.0              # the stack echoes the command instead of measuring the angle
        if name == "pose_jumps":
            op["jump_rate"] = op["jump_rate"]
    for name in GROUPS:
        op["on_" + name] = float(on[name])
    return op


# yaml key -> parameter name
_KEY = {("timing", "period_scale"): "period_scale", ("timing", "jitter"): "period_jitter", ("timing", "stale"): "stale",
        ("pose", "delay"): "pose_delay", ("pose", "xy_std"): "pose_xy_std", ("pose", "yaw_std"): "pose_yaw_std",
        ("pose", "speed_gain"): "pose_speed_gain", ("pose", "xy_speed"): "pose_xy_speed",
        ("pose", "tail_dof"): "tail_dof", ("pose", "frame_offset"): "frame_offset", ("v_y", "cog_shift"): "vy_cog",
        ("pose_drift", "along"): "drift_along", ("pose_drift", "lateral"): "drift_lateral",
        ("pose_drift", "yaw"): "drift_yaw", ("pose_drift", "tau"): "drift_tau",
        ("pose_jumps", "rate"): "jump_rate", ("pose_jumps", "size"): "jump_size", ("pose_jumps", "yaw"): "jump_yaw",
        ("pose_jumps", "recover_tau"): "jump_tau",
        ("map_offset", "dx"): "map_dx", ("map_offset", "dy"): "map_dy", ("map_offset", "dyaw"): "map_dyaw",
        ("ekf", "delay"): "ekf_delay", ("ekf", "lag_tau"): "ekf_tau",
        ("v_x", "scale"): "vx_scale", ("v_x", "offset"): "vx_offset", ("v_x", "std"): "vx_std",
        ("v_x", "slip_gain"): "vx_slip_gain", ("v_x", "deadband"): "vx_deadband", ("v_x", "std_speed"): "vx_std_speed",
        ("v_x", "pose_weight"): "vx_pose", ("v_x", "pose_tau"): "vx_pose_tau", ("v_x", "zero_to_0.1"): "vx_zero_sub",
        ("v_y", "tau"): "vy_tau",
        ("v_y", "pose_weight"): "vy_pose", ("v_y", "gain"): "vy_gain", ("v_y", "bias"): "vy_bias", ("v_y", "std"): "vy_std",
        ("yaw_rate", "extra_delay"): "r_delay", ("yaw_rate", "scale"): "r_scale", ("yaw_rate", "bias"): "r_bias",
        ("yaw_rate", "drift"): "r_drift", ("yaw_rate", "drift_tau"): "r_drift_tau", ("yaw_rate", "std"): "r_std",
        ("yaw_rate", "vibration"): "r_vib", ("yaw_rate", "noise_tau"): "r_noise_tau",
        **{("lidar", k): "lidar_" + k for k in ("mount_x", "mount_yaw", "latency", "sweep", "std", "std_range", "bias",
                                               "yaw_jitter", "dropout", "dropout_far", "long", "blobs", "self_angle",
                                               "self_prob", "self_range")},
        ("steering", "gain"): "steer_gain", ("steering", "lag_tau"): "steer_tau", ("steering", "rate_limit"): "steer_rate"}


def stack(ops):
    return {k: np.asarray([o[k] for o in ops], np.float32) for k in ops[0]}


def neutral_batch(n):
    op = dict(NEUTRAL, **{"on_" + g: 0.0 for g in GROUPS})
    return stack([op] * n)


# ---------------------------------------------------------------------------------------------------------- JAX
def init(op, car):
    car = jnp.asarray(car, jnp.float32)
    z3 = jnp.zeros(3, jnp.float32)
    th0 = car[TH]
    bx0 = car[X] + (op["frame_offset"] - op["vy_cog"]) * jnp.cos(th0)
    by0 = car[Y] + (op["frame_offset"] - op["vy_cog"]) * jnp.sin(th0)
    return {"hist": jnp.broadcast_to(car, (HIST, 10)), "lag": car[jnp.array([VX, VY, R_])], "drift": z3,
            "jump": z3, "r_drift": jnp.float32(0.0), "steer": car[ST], "prev": car,
            "echo": jnp.zeros((ECHO,), jnp.float32), "t": jnp.float32(0.0),
            "pose_prev": car[jnp.array([X, Y])], "base_prev": jnp.stack([bx0, by0]), "th_prev": th0,
            "n_since": jnp.int32(0), "vy_pose": jnp.float32(0.0), "vx_pose": car[VX],
            "r_noise": jnp.float32(0.0)}


def push(os, car):
    return dict(os, hist=jnp.roll(os["hist"], 1, axis=0).at[0].set(car), n_since=os["n_since"] + 1)


def substeps(op, key):
    """World steps of this control period: the real period is period_scale * 40 ms (+ jitter), rounded
    stochastically to 10 ms so that its mean is right."""
    k1, k2 = jax.random.split(key)
    period = op["period_scale"] * NOMINAL_PERIOD + op["period_jitter"] * jax.random.normal(k1)
    n = jnp.floor(period / DT + jax.random.uniform(k2))
    return jnp.clip(n, 2, MAX_SUB).astype(jnp.int32)


def _ou(x, tau, sigma, dt, noise):
    a = jnp.exp(-dt / jnp.maximum(tau, 1e-3))
    return a * x + sigma * jnp.sqrt(1.0 - a * a) * noise


def observe(op, os, steer_cmd, key):
    """Observation of this control step. steer_cmd: the steering command issued last step (rad, as sent).
    Returns (obs (10,), new obs state)."""
    k = jax.random.split(key, 6)
    # heavy-tailed measurement noise (the car's residuals have kurtosis 5.6-12): Student-t scaled to unit variance
    dof = jnp.maximum(op["tail_dof"], 2.5)
    n = jax.random.t(k[0], dof, (12,)) * jnp.sqrt((dof - 2.0) / dof)
    dt = op["period_scale"] * NOMINAL_PERIOD
    h = os["hist"]
    idx = lambda s: jnp.clip(jnp.round(s / DT).astype(jnp.int32), 0, HIST - 1)   # noqa: E731

    # ---- pose: delayed true pose + map offset + slow drift (car frame) + decaying jumps + white noise
    p = h[idx(op["pose_delay"])]
    th = p[TH]
    c, s = jnp.cos(th), jnp.sin(th)
    drift = jnp.stack([_ou(os["drift"][0], op["drift_tau"], op["drift_along"], dt, n[0]),
                       _ou(os["drift"][1], op["drift_tau"], op["drift_lateral"], dt, n[1]),
                       _ou(os["drift"][2], op["drift_tau"], op["drift_yaw"], dt, n[2])])
    jumped = jax.random.uniform(k[1]) < op["jump_rate"] * dt
    jump = os["jump"] * jnp.exp(-dt / jnp.maximum(op["jump_tau"], 1e-3))
    jump = jump + jumped * jnp.stack([op["jump_size"] * n[3], op["jump_size"] * n[4], op["jump_yaw"] * n[5]])
    speed = jnp.abs(p[VX])
    white = 1.0 + op["pose_speed_gain"] * speed
    sxy = op["pose_xy_std"] * white + op["pose_xy_speed"] * speed     # [car: 5 mm + 2.5 mm per m/s]
    ex = c * drift[0] - s * drift[1] + jump[0] + op["map_dx"] + sxy * n[6]
    ey = s * drift[0] + c * drift[1] + jump[1] + op["map_dy"] + sxy * n[7]
    eth = drift[2] + jump[2] + op["map_dyaw"] + op["pose_yaw_std"] * white * n[8]
    # reported point: frame_offset along the body x axis from the simulator's position (base_link behind the CoG
    # until 2026-02, the CoG since); its pose-derived lateral velocity then contains frame_offset * yaw rate
    x_o = p[X] + c * op["frame_offset"] + ex
    y_o = p[Y] + s * op["frame_offset"] + ey
    th_o = jnp.arctan2(jnp.sin(th + eth), jnp.cos(th + eth))

    # ---- twist (EKF): delayed, first-order lag, then per-channel errors
    q = h[idx(op["ekf_delay"])]
    q_r = h[idx(op["ekf_delay"] + op["r_delay"])]
    raw = jnp.stack([q[VX], q[VY], q_r[R_]])
    a = jnp.where(op["ekf_tau"] > 1e-4, 1.0 - jnp.exp(-dt / jnp.maximum(op["ekf_tau"], 1e-4)), 1.0)
    lag = os["lag"] + a * (raw - os["lag"])
    a_x = (h[0, VX] - h[4, VX]) / (4 * DT)                                         # wheel slip under drive / brake
    # pose-derived body velocities: finite difference of the observed pose, low-passed (car_state_node at 100 Hz:
    # differentiates base_link, which sits vy_cog behind the CoG, then adds +vy_cog * r_o back at line 220;
    # dt_step = actual world time since the previous observe(), th_v = 100 Hz average heading over the step)
    has_prev = os["n_since"] > 0
    dt_step = jnp.maximum(os["n_since"], 1).astype(jnp.float32) * DT
    co, so = jnp.cos(th_o), jnp.sin(th_o)
    xb_o, yb_o = x_o - op["vy_cog"] * co, y_o - op["vy_cog"] * so
    dth_s = jnp.arctan2(jnp.sin(th_o - os["th_prev"]), jnp.cos(th_o - os["th_prev"]))
    th_v = th_o - 0.5 * jnp.maximum(1.0 - DT / dt_step, 0.0) * dth_s
    cv, sv_h = jnp.cos(th_v), jnp.sin(th_v)
    dpx, dpy = x_o - os["pose_prev"][0], y_o - os["pose_prev"][1]
    dbx, dby = xb_o - os["base_prev"][0], yb_o - os["base_prev"][1]
    vbx = jnp.where(has_prev, (cv * dpx + sv_h * dpy) / dt_step, lag[0])
    vby = jnp.where(has_prev, (-sv_h * dbx + cv * dby) / dt_step, lag[1] - op["vy_cog"] * lag[2])
    ax_ = 1.0 - jnp.exp(-dt_step / jnp.maximum(op["vx_pose_tau"], 1e-3))
    ay_ = 1.0 - jnp.exp(-dt_step / jnp.maximum(op["vy_tau"], 1e-3))
    vx_pose = jnp.where(has_prev, os["vx_pose"] + ax_ * (jnp.clip(vbx, -15.0, 15.0) - os["vx_pose"]), lag[0])
    vy_pose = jnp.where(has_prev, os["vy_pose"] + ay_ * (jnp.clip(vby, -2.0, 2.0) - os["vy_pose"]), vby)   # node clamps +-2 m/s
    vx_src = (1.0 - op["vx_pose"]) * lag[0] + op["vx_pose"] * vx_pose
    sv = op["vx_std"] + op["vx_std_speed"] * speed                    # [car: 0.02 + 0.03 v, up to 0.04 + 0.055 v]
    vx_o = op["vx_scale"] * vx_src + op["vx_offset"] + op["vx_slip_gain"] * a_x + sv * n[9]
    vx_o = jnp.where(jnp.abs(lag[0]) < op["vx_deadband"], 0.0, vx_o)
    standing = jnp.abs(h[0, VX]) < 0.02
    vx_o = jnp.where((op["vx_zero_sub"] > 0.5) & standing, 0.1, vx_o)  # gym_bridge: v_x == 0 -> 0.1
    vy_o = ((1.0 - op["vy_pose"]) * op["vy_gain"] * lag[1] + op["vy_pose"] * vy_pose
            + op["vy_bias"] + op["vy_std"] * n[10])
    r_drift = _ou(os["r_drift"], op["r_drift_tau"], op["r_drift"], dt, jax.random.normal(k[2]))
    ar = jnp.where(op["r_noise_tau"] > 1e-4, jnp.exp(-dt / jnp.maximum(op["r_noise_tau"], 1e-4)), 0.0)
    r_noise = ar * os["r_noise"] + jnp.sqrt(1.0 - ar * ar) * (op["r_std"] + op["r_vib"] * speed) * n[11]  # coloured
    r_o = op["r_scale"] * lag[2] + op["r_bias"] + r_drift + r_noise
    vy_o = vy_o + op["vy_cog"] * r_o                                  # car_state_node: v_y_cog = v_y + yaw rate * 0.135

    # ---- steering: echo of the command `steer_echo` control steps ago (lagged, scaled) or the true angle
    echo = jnp.roll(os["echo"], 1).at[0].set(steer_cmd)
    cmd = echo[jnp.clip(op["steer_echo"].astype(jnp.int32), 0, ECHO - 1)]
    b = jnp.where(op["steer_tau"] > 1e-4, 1.0 - jnp.exp(-dt / jnp.maximum(op["steer_tau"], 1e-4)), 1.0)
    target = os["steer"] + b * (op["steer_gain"] * cmd - os["steer"])
    step_max = op["steer_rate"] * dt                                  # car_state_node: servo model, 3.5 rad/s
    st_echo = os["steer"] + jnp.clip(target - os["steer"], -step_max, step_max)
    st_o = jnp.where(op["steer_true"] > 0.5, h[0, ST], st_echo)

    slip = jnp.arctan2(vy_o, jnp.maximum(jnp.abs(vx_o), 0.5))
    obs = jnp.stack([r_o, vx_o, vy_o, th_o, jnp.cos(th_o), jnp.sin(th_o), x_o, y_o, slip, st_o])
    stale = jax.random.uniform(k[3]) < op["stale"]
    obs = jnp.where(stale, os["prev"], obs)
    os = dict(os, lag=lag, drift=drift, jump=jump, r_drift=r_drift, steer=st_echo, echo=echo, prev=obs, t=os["t"] + dt_step,
              pose_prev=jnp.stack([x_o, y_o]), base_prev=jnp.stack([xb_o, yb_o]), th_prev=th_o,
              n_since=jnp.int32(0), vy_pose=vy_pose, vx_pose=vx_pose, r_noise=r_noise)
    return obs, os
