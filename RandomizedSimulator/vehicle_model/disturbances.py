"""Episode sampling for ``model.py``: the car the controller is told about, and the car it actually drives.

    nominal = load_car("yokomo1_car_parameters.yml")
    ep, told = sample(nominal, spec, rng)              # one episode
    eps, tolds = sample_batch(nominal, spec, rng, n)   # stacked for model.rollout_batch

Three layers per episode:

1. **Base car** (``car_base``): with probability ``p`` a realistic F1TENTH-class car is drawn from the spec's
   ranges, otherwise the car file ``nominal`` is used. It has every car-file parameter plus the nominal control
   delay. This is what the controller is told (``told``, exactly), together with the expected friction
   ``mu_expected``. On the real car the told values are the car file and the measured delay.
2. **Mismatch** (``car_params``): the real car is not its file. The simulated car is the base car times sampled
   factors (tyres per axle, inertia, CoG, servo, ESC gains, ...).
3. **Disturbances** on top: actuators, delay errors, friction drift and patches, battery, residual network,
   bumps, slope.

Every group in the spec has ``p`` (share of episodes where it is on) and ranges ``[lo, hi]``. Groups that are off
take their neutral value, so a spec with every ``p: 0`` reproduces the gym's model exactly with the car file.
"""
from pathlib import Path

import numpy as np
import yaml

from .model import MU_MAX, N_PATCHES, RES_HIDDEN, RES_IN

GYM_CAR_DIR = Path(__file__).resolve().parents[2] / "utilities" / "car_files"
DEFAULT_SPEC = Path(__file__).resolve().parents[1] / "config" / "disturbances.yaml"

# physics parameters of the car file that the model uses
CAR_KEYS = ["mu", "lf", "lr", "h", "m", "I_z", "g", "B_f", "C_f", "D_f", "E_f", "B_r", "C_r", "D_r", "E_r", "servo_p",
            "s_min", "s_max", "sv_min", "sv_max", "a_min", "a_max", "v_min", "v_max", "v_switch", "steering_diff_low",
            "c_rr", "v_dead", "curve_resistance_factor", "brake_multiplier", "accel_multiplier",
            "steering_multiplier"]
# what the controller is told: the base car (without g, v_dead, mu) plus size, delay and expected friction
TOLD_KEYS = [k for k in CAR_KEYS if k not in ("g", "v_dead", "mu")] + ["width", "length", "delay", "mu"]

# neutral values of everything that is not in the car file
NEUTRAL = {
    "blend_speed": 1.75,
    "delay_steer": 0.0, "delay_accel": 0.0, "drop_prob": 0.0, "delay_jitter": 0.0, "delay_drift": 0.0,
    "delay_drift_tau": 30.0,
    "steer_gain_left": 1.0, "steer_gain_right": 1.0, "steer_cubic": 0.0, "steer_offset": 0.0, "steer_backlash": 0.0,
    "servo_second_order": 0.0, "servo_omega": 25.0, "servo_zeta": 0.8, "trim_sigma": 0.0, "trim_tau": 30.0,
    "accel_deadzone": 0.0, "motor_tau": 0.0, "motor_v_noload": 1e6, "reverse_gain": 1.0,
    "battery_level": 1.0, "battery_drain": 0.0, "battery_sag": 0.0,
    "mu_sigma": 0.0, "mu_tau": 30.0, "mu_trend": 0.0, "mu_drop": 0.0, "mu_drop_tau": 300.0,
    "bump_rate": 0.0, "bump_size": 0.0, "bump_yaw_ratio": 3.0, "slope_x": 0.0, "slope_y": 0.0,
    "quant_steer": 0.0, "quant_accel": 0.0,
    "cmd_noise_decay": np.ones(2), "cmd_noise_chol": np.zeros((2, 2)),
    "servo_load_rate": 0.0, "servo_load_angle": 0.0, "servo_battery": 0.0,
    "heat_gain": 0.0, "heat_tau": 300.0,
    "cmd_lowpass": 1.0,
    "mu_warm": 0.0, "mu_warm_tau": 60.0,
}


# disturbance groups in the order sample() draws them; ep["on_<group>"] records whether each was on
GROUPS = ["car_base", "car_params", "blend", "delay", "steering", "drive", "battery", "friction_drift",
          "command_noise", "quantisation", "servo_load", "servo_battery", "motor_heat", "friction_patches", "residual",
          "bumps", "slope", "command_filter", "tyre_warmup"]


def command_noise(std, tau, rho, dt=0.01):
    """Exact discretisation of a 2-D OU process on [steering, acceleration].

    dx_i = -x_i / tau_i dt + dW_i, with the driving noises correlated by ``rho`` and scaled so that the
    stationary std of channel i is std[i]. Over dt: x' = decay * x + L n, n ~ N(0, I), where
    L L^T = Q_ij = B_ij (1 - exp(-(1/tau_i + 1/tau_j) dt)) / (1/tau_i + 1/tau_j), B = driving covariance."""
    th = 1.0 / np.asarray(tau, float)
    std = np.asarray(std, float)
    q = 2.0 * th * std ** 2  # driving intensity per channel for stationary std
    B = np.array([[q[0], rho * np.sqrt(q[0] * q[1])], [rho * np.sqrt(q[0] * q[1]), q[1]]])
    S = th[:, None] + th[None, :]
    Q = B * (1.0 - np.exp(-S * dt)) / S
    return np.exp(-th * dt), np.linalg.cholesky(Q + 1e-18 * np.eye(2))


def load_car(name, delay=0.04):
    """Car file -> flat dict of floats (Pacejka lists split into B/C/D/E). ``delay``: its measured control delay."""
    raw = yaml.safe_load(open(GYM_CAR_DIR / name, encoding="utf-8"))
    out = {k: float(v) for k, v in raw.items() if isinstance(v, (int, float))}
    for axle, key in (("f", "C_Pf"), ("r", "C_Pr")):
        for letter, value in zip("BCDE", raw[key]):
            out[f"{letter}_{axle}"] = float(value)
    out.setdefault("steering_diff_low", 0.0)
    out.setdefault("v_dead", 0.05)
    out.setdefault("delay", delay)
    return out


def load_spec(path=DEFAULT_SPEC):
    return yaml.safe_load(open(path, encoding="utf-8"))


def _draw(rng, r, log=False):
    lo, hi = float(r[0]), float(r[1])
    if log:
        return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return float(rng.uniform(lo, hi))


def sample_base_car(nominal, c, rng):
    """A realistic F1TENTH-class car (spec group ``car_base``). Keys not drawn are taken from ``nominal``."""
    car = dict(nominal)
    d = {k: _draw(rng, r) for k, r in c["uniform"].items()}
    d.update({k: _draw(rng, r, log=True) for k, r in c["log_uniform"].items()})
    wb = d.pop("wheelbase")
    car["lr"] = wb * d.pop("cog_rear_share")
    car["lf"] = wb - car["lr"]
    car["length"] = wb * d.pop("length_over_wheelbase")
    car["I_z"] = d.pop("inertia_factor") * d["m"] * (car["length"] ** 2 + d["width"] ** 2) / 12.0  # box of the car
    if "min_turn_radius" in d:  # steering lock from the turning radius of the rear axle centre: R = L / tan(s_max)
        d["s_max"] = float(np.arctan(wb / d.pop("min_turn_radius")))
    car.update(d)
    car["s_min"], car["sv_min"], car["a_min"] = -car["s_max"], -car["sv_max"], -car["a_max"]
    car["v_switch"] = min(car["v_switch"], car["v_max"])
    return car


def _patches(ep, g, active, rng, track_points):
    """Friction patches: rotated rectangles (floor tiles) or ellipses (dust, wet spots) with a constant mu factor.

    Centres are drawn near ``track_points`` (an (N, 2) array, e.g. the centre line) when given, else uniformly in
    the spec's ``area``. Unused slots get log factor 0 (no effect)."""
    n = N_PATCHES
    for k in ("patch_x", "patch_y", "patch_angle", "patch_rect", "patch_log_mu"):
        ep[k] = np.zeros(n)
    ep["patch_a"], ep["patch_b"] = np.ones(n), np.ones(n)
    if not active:
        return
    f = g["friction_patches"]
    count = int(rng.integers(f["count"][0], f["count"][1] + 1))
    for i in range(min(count, n)):
        if track_points is not None:
            cx, cy = track_points[rng.integers(len(track_points))] + rng.normal(0.0, f.get("off_track_std", 0.3), 2)
        else:
            cx, cy = rng.uniform(f["area"][0], f["area"][1], 2)
        a = _draw(rng, f["half_size"], log=True)
        ep["patch_x"][i], ep["patch_y"][i] = cx, cy
        ep["patch_a"][i], ep["patch_b"][i] = a, a / _draw(rng, f["aspect"], log=True)
        ep["patch_angle"][i] = rng.uniform(0.0, np.pi)
        ep["patch_rect"][i] = float(rng.uniform() < f["p_rectangle"])
        ep["patch_log_mu"][i] = np.log(_draw(rng, f["factor"], log=True))


def _residual(ep, g, active, rng):
    """Random tanh network (fixed per episode); output scale 0 when off."""
    ep["res_w1"] = rng.normal(0.0, 1.0 / np.sqrt(RES_IN), (RES_HIDDEN, RES_IN))
    ep["res_b1"] = rng.normal(0.0, 0.5, RES_HIDDEN)
    ep["res_w2"] = rng.normal(0.0, 1.0 / np.sqrt(RES_HIDDEN), (3, RES_HIDDEN))
    ep["res_b2"] = rng.normal(0.0, 0.3, 3)
    ep["res_scale"] = np.zeros(3)
    if active:
        r = g["residual"]
        ep["res_scale"] = np.array([_draw(rng, r[k]) for k in ("ax", "ay", "yaw")])


def sample(nominal, spec, rng, track_points=None):
    """One episode: (ep, told), both flat dicts. ``track_points``: optional (N, 2) points where patches may lie."""
    g = spec["groups"]
    active = {}

    def on(name):
        active[name] = name in g and rng.uniform() < g[name].get("p", 1.0)
        return active[name]

    base = sample_base_car(nominal, g["car_base"], rng) if on("car_base") else dict(nominal)
    base["mu"] = _draw(rng, spec["mu_expected"])  # expected friction of the scenario
    told = {k: float(base[k]) for k in TOLD_KEYS}

    ep = {k: base[k] for k in CAR_KEYS}
    ep.update(NEUTRAL)
    if on("car_params"):  # the real car differs from what is told
        cp = g["car_params"]
        for key, r in cp["factors"].items():
            ep[key] *= _draw(rng, r, log=True)
        shift = _draw(rng, cp["cog_shift"]) * (ep["lf"] + ep["lr"])  # CoG moves, wheelbase stays
        ep["lf"], ep["lr"] = ep["lf"] + shift, ep["lr"] - shift
        for key, r in cp.get("offsets", {}).items():
            ep[key] += _draw(rng, r)
        ep["curve_resistance_factor"] = max(ep["curve_resistance_factor"], 0.0)   # no energy from cornering
        ep["mu"] = min(ep["mu"], MU_MAX)
        ep["C_f"], ep["C_r"] = min(ep["C_f"], 1.9), min(ep["C_r"], 1.9)          # C > 2 reverses the tyre force
        ep["sv_min"], ep["s_min"], ep["a_min"] = -ep["sv_max"], -ep["s_max"], -ep["a_max"]
    if on("blend"):
        ep["blend_speed"] = _draw(rng, g["blend"]["speed"])
    if on("delay"):  # the told delay is base["delay"]; the real one is off by an offset and drifts
        d = g["delay"]
        steer = max(0.0, base["delay"] + _draw(rng, d["offset"]))
        ep["delay_steer"] = steer
        ep["delay_accel"] = max(0.0, steer + _draw(rng, d["accel_minus_steer"]))
        ep["delay_drift"] = _draw(rng, d["drift"])
        ep["delay_drift_tau"] = _draw(rng, d["drift_tau"], log=True)
        ep["delay_jitter"] = _draw(rng, d["jitter"])
        ep["drop_prob"] = _draw(rng, d["drop_prob"])
    else:
        ep["delay_steer"] = ep["delay_accel"] = base["delay"]
    if on("steering"):
        s = g["steering"]
        asym = _draw(rng, s["left_right_asymmetry"])
        ep["steer_gain_left"], ep["steer_gain_right"] = 1.0 + asym, 1.0 - asym
        ep["steer_cubic"] = _draw(rng, s["cubic"])
        ep["steer_offset"] = _draw(rng, s["offset"])
        ep["steer_backlash"] = _draw(rng, s["backlash"])
        ep["steering_diff_low"] += _draw(rng, s["deadband"])
        ep["trim_sigma"] = _draw(rng, s["trim_drift"])
        ep["trim_tau"] = _draw(rng, s["trim_tau"], log=True)
        if rng.uniform() < s["p_second_order"]:
            ep["servo_second_order"] = 1.0
            ep["servo_omega"] = _draw(rng, s["omega"], log=True)
            ep["servo_zeta"] = _draw(rng, s["zeta"])
    if on("drive"):
        d = g["drive"]
        ep["accel_deadzone"] = _draw(rng, d["deadzone"])
        ep["motor_tau"] = _draw(rng, d["tau"])
        ep["reverse_gain"] = _draw(rng, d["reverse_gain"])
        if rng.uniform() < d["p_back_emf"]:
            ep["motor_v_noload"] = ep["v_max"] * _draw(rng, d["v_noload_over_v_max"])
    if on("battery"):
        b = g["battery"]
        ep["battery_level"] = _draw(rng, b["level"])
        ep["battery_drain"] = _draw(rng, b["drain_per_s"])
        ep["battery_sag"] = _draw(rng, b["sag"])
    if on("friction_drift"):
        f = g["friction_drift"]
        ep["mu_sigma"] = _draw(rng, f["sigma"])
        ep["mu_tau"] = _draw(rng, f["tau"], log=True)
        ep["mu_trend"] = _draw(rng, f["trend_per_s"]) if "trend_per_s" in f else 0.0
        if "drop" in f:   # 2026-11-23: bounded start -> end change instead of the linear trend
            ep["mu_drop"] = _draw(rng, f["drop"])
            ep["mu_drop_tau"] = _draw(rng, f["drop_tau"], log=True)
    if on("command_noise"):
        c = g["command_noise"]
        std = [_draw(rng, c["steer_std"]), _draw(rng, c["accel_std"])]
        tau = [_draw(rng, c["steer_tau"], log=True), _draw(rng, c["accel_tau"], log=True)]
        ep["cmd_noise_decay"], ep["cmd_noise_chol"] = command_noise(std, tau, _draw(rng, c["correlation"]))
    if on("quantisation"):
        ep["quant_steer"] = _draw(rng, g["quantisation"]["steer"])
        ep["quant_accel"] = _draw(rng, g["quantisation"]["accel"])
    if on("servo_load"):
        ep["servo_load_rate"] = _draw(rng, g["servo_load"]["rate_loss"])
        ep["servo_load_angle"] = _draw(rng, g["servo_load"]["angle_loss"])
    if on("servo_battery"):
        ep["servo_battery"] = _draw(rng, g["servo_battery"]["coupling"])
    if on("motor_heat"):
        ep["heat_gain"] = _draw(rng, g["motor_heat"]["gain_loss"])
        ep["heat_tau"] = _draw(rng, g["motor_heat"]["tau"], log=True)
    _patches(ep, g, on("friction_patches"), rng, track_points)
    _residual(ep, g, on("residual"), rng)
    if on("bumps"):
        ep["bump_rate"] = _draw(rng, g["bumps"]["rate"])
        ep["bump_size"] = _draw(rng, g["bumps"]["size"])
    if on("tyre_warmup"):
        ep["mu_warm"] = _draw(rng, g["tyre_warmup"]["gain"])
        ep["mu_warm_tau"] = _draw(rng, g["tyre_warmup"]["tau"], log=True)
    if on("command_filter"):
        ep["cmd_lowpass"] = _draw(rng, g["command_filter"]["alpha"])
    if on("slope"):
        angle, heading = _draw(rng, g["slope"]["angle"]), rng.uniform(0.0, 2 * np.pi)
        ep["slope_x"], ep["slope_y"] = (9.81 * np.sin(angle) * np.cos(heading),
                                        9.81 * np.sin(angle) * np.sin(heading))
    for name in GROUPS:   # which groups are on in this episode
        ep["on_" + name] = float(active.get(name, False))
    return ep, told


def nominal_ep(told, track_points=None):
    """The car as told, without any disturbance: what a model-based controller would predict with."""
    ep = {k: told.get(k, {"g": 9.81, "v_dead": 0.05}.get(k)) for k in CAR_KEYS}
    ep.update(NEUTRAL)
    ep["delay_steer"] = ep["delay_accel"] = told["delay"]
    rng = np.random.default_rng(0)
    _patches(ep, {}, False, rng, track_points)
    _residual(ep, {}, False, rng)
    for name in GROUPS:
        ep["on_" + name] = 0.0
    return ep


# ep keys each group sets (car_base is the told car itself, not a disturbance)
GROUP_KEYS = {
    "car_params": [k for k in CAR_KEYS if k != "steering_diff_low"],
    "blend": ["blend_speed"],
    "delay": ["delay_steer", "delay_accel", "delay_drift", "delay_drift_tau", "delay_jitter", "drop_prob"],
    "steering": ["steer_gain_left", "steer_gain_right", "steer_cubic", "steer_offset", "steer_backlash",
                 "steering_diff_low", "trim_sigma", "trim_tau", "servo_second_order", "servo_omega", "servo_zeta"],
    "drive": ["accel_deadzone", "motor_tau", "reverse_gain", "motor_v_noload"],
    "battery": ["battery_level", "battery_drain", "battery_sag"],
    "friction_drift": ["mu_sigma", "mu_tau", "mu_trend", "mu_drop", "mu_drop_tau"],
    "command_noise": ["cmd_noise_decay", "cmd_noise_chol"],
    "quantisation": ["quant_steer", "quant_accel"],
    "servo_load": ["servo_load_rate", "servo_load_angle"],
    "servo_battery": ["servo_battery"],
    "motor_heat": ["heat_gain", "heat_tau"],
    "friction_patches": ["patch_log_mu"],
    "residual": ["res_scale"],
    "bumps": ["bump_rate", "bump_size"],
    "slope": ["slope_x", "slope_y"],
    "command_filter": ["cmd_lowpass"],
    "tyre_warmup": ["mu_warm", "mu_warm_tau"],
}


def neutralize(ep, told, groups):
    """Copy of ``ep`` with the given disturbance groups switched off (their neutral / told values), everything
    else as drawn: paired ablations on the same episode."""
    ref = nominal_ep(told)
    out = {k: np.copy(v) for k, v in ep.items()}
    for g in groups:
        for k in GROUP_KEYS[g]:
            out[k] = np.copy(ref[k])
        out["on_" + g] = 0.0
    return out


def stack(eps):
    """List of episode dicts -> dict of stacked float32 / int32 arrays."""
    out = {k: np.stack([np.asarray(e[k]) for e in eps]) for k in eps[0]}
    return {k: v.astype(np.int32 if v.dtype.kind == "i" else np.float32) for k, v in out.items()}


def sample_batch(nominal, spec, rng, n, track_points=None):
    """n episodes, stacked leaf by leaf (float32 / int32), for model.rollout_batch. ``track_points``: one (N, 2)
    array for all episodes or a list of n arrays (one map per episode)."""
    per_ep = track_points if isinstance(track_points, (list, tuple)) else [track_points] * n
    eps, tolds = zip(*(sample(nominal, spec, rng, per_ep[i]) for i in range(n)))
    return stack(eps), list(tolds)
