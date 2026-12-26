"""Car dynamics with sim-to-real disturbances, batched in JAX.

The physics core is the gym's single-track Pacejka model blended into a kinematic bicycle at low speed
(``sim/f110_sim/envs/dynamic_model_pacejka_jax.py``, ``ODE:ks_pacejka``); its step functions are reused. Around it
sit the parts that differ between sim and the real car, each driven by one episode parameter set
(``disturbances.sample``):

    command -> delay line (steering and throttle separately; offset to the told delay, slow drift, jitter,
               dropped packets)
            -> command quantisation (PWM / ESC resolution) and short-correlated command noise (2-D OU process,
               own std and correlation time per channel, correlated driving noise)
            -> steering chain: multiplier, left/right gain, nonlinearity, constant offset + trim drift, angle
               deficit under cornering load, backlash, servo (first-order P servo or second-order servo) slowed by
               cornering load and low battery, rate and angle limits
            -> drive chain: dead zone, accel/brake multipliers, reverse gain, battery gain (level, drain, sag
               under load), motor heating, motor lag, back-EMF speed limit, gym acceleration limits, rolling
               resistance
            -> Pacejka / kinematic physics with friction mu(t, x, y) and per-axle grip
            -> residual accelerations: a small random network of state and action, fixed per episode; bumps;
               floor slope

With every disturbance off and zero delay one step equals ``car_dynamics_pacejka_jax(..., 'ODE:ks_pacejka')``
(checked by ``check.py``). The control delay is part of this model: run the gym with ``CONTROL_DELAY = 0``.

One call of ``step`` advances one episode by ``DT`` = 0.01 s. ``rollout`` scans over time and is vmapped
over episodes by ``rollout_batch``.
"""
from functools import partial

import jax
import jax.numpy as jnp

from sim.f110_sim.envs.dynamic_model_pacejka_jax import (
    _accl_constraints, _apply_longitudinal_multipliers, _blend_states_circular_yaw, _ks_step, _next_step_output,
    _pacejka_step, _rolling_resistance_accel, _steering_constraints,
)

DT = 0.01  # [s] simulation step, the gym's TIMESTEP_SIM
MU_MAX = 1.4  # cap on the friction at any time and place (base x drift x trend x patch); no indoor floor grips more
DELAY_SLOTS = 32  # command history length: delays up to 0.31 s
N_PATCHES = 8  # slots for friction patches on the map (unused slots have factor 1)
RES_IN, RES_HIDDEN = 6, 16  # residual network: inputs (v_x, v_y, yaw rate, steering angle, steer cmd, accel cmd)
RES_SCALE_IN = (10.0, 2.0, 4.0, 0.4, 0.4, 8.0)  # input normalisation


def init_state(car_state, ep):
    """Episode start. ``car_state``: the gym's 10-entry state."""
    z = jnp.float32(0.0)
    car_state = jnp.asarray(car_state, jnp.float32)
    return {
        "car": car_state,
        "buf": jnp.zeros((DELAY_SLOTS, 2), jnp.float32),  # newest command first
        "applied": jnp.zeros(2, jnp.float32),  # command that reached the actuators last step
        "backlash": car_state[9],  # steering target after the backlash
        "servo_rate": z,  # second-order servo: angular rate of the steering
        "a_act": z,  # drive: lagged acceleration
        "mu_ou": z, "trim": z, "delay_ou": z,  # slow drifts (OU): log friction, steering trim, delay [s]
        "cmd_noise": jnp.zeros(2, jnp.float32),  # short-correlated noise on [steering, acceleration]
        "cmd_f": jnp.zeros(2, jnp.float32),  # command after the gym_bridge low-pass
        "heat": z,  # motor temperature state, 0 = cold, ~1 = sustained full current
        "t": z,
        # battery swap (2026-11-20, swap_battery): own clocks of the battery, the friction trend and the tyre warm-up;
        # without a swap they equal t (and bat0 = the episode's battery level), so nothing changes
        "bat0": jnp.asarray(ep["battery_level"], jnp.float32), "t_bat": z, "t_mu": z, "t_warm": z,
    }


SWAP_KEYS = ("bat0", "t_bat", "t_mu", "t_warm")   # kept over a crash reset like the slow drifts


def swap_battery(ep, s, key):
    """Battery swap: a fresh pack (level = the episode's start level +-3 %, at most full), the motor has
    cooled for 60 s, half the friction trend is kept, the tyres have cooled halfway (their warm-up restarts from half
    its progress). The car itself is reset by the caller (stopped, restarted at a new pose)."""
    lvl = jnp.clip(ep["battery_level"] + jax.random.uniform(key, (), minval=-0.03, maxval=0.03), 0.8, 1.0)
    return dict(s, bat0=lvl, t_bat=jnp.float32(0.0), t_mu=0.5 * s["t_mu"], t_warm=0.5 * s["t_warm"],
                heat=s["heat"] * jnp.exp(-60.0 / jnp.maximum(ep["heat_tau"], 1e-3)))


def drift_log(ep, s):
    """log friction change over the session: the floor starts grippier and settles at a lower value
    (dust) along an exponential, log mu += drop (exp(-t / tau) - 1/2), centred on the identified value (start +drop/2,
    end -drop/2; drop < 0: grip rises); plus a small zero-mean OU wander and the tyre warm-up. Bounded at all times
    (the old linear trend mu_trend is kept for old episode sets, 0 when sampled now)."""
    drop = ep["mu_drop"] * (jnp.exp(-s["t_mu"] / jnp.maximum(ep["mu_drop_tau"], 1.0)) - 0.5)
    warm = ep["mu_warm"] * (1.0 - jnp.exp(-s["t_warm"] / jnp.maximum(ep["mu_warm_tau"], 1.0)))   # tyres warming up
    return s["mu_ou"] + ep["mu_trend"] * s["t_mu"] + drop + warm


def _friction(ep, s):
    """mu at this time and place: base * exp(OU drift + trend * t) * factor of the patch the car is on.

    Patches are rotated rectangles or ellipses with sharp edges; outside them the floor is uniform. Where patches
    overlap, the later one wins (it lies on top).
    """
    x, y = s["car"][6], s["car"][7]
    dx, dy = x - ep["patch_x"], y - ep["patch_y"]
    c, s_ = jnp.cos(ep["patch_angle"]), jnp.sin(ep["patch_angle"])
    u, v = (c * dx + s_ * dy) / ep["patch_a"], (-s_ * dx + c * dy) / ep["patch_b"]
    inside = jnp.where(ep["patch_rect"] > 0.5, jnp.maximum(jnp.abs(u), jnp.abs(v)) < 1.0, u * u + v * v < 1.0)
    inside = inside & (ep["patch_log_mu"] != 0.0)
    top = jnp.max(jnp.where(inside, jnp.arange(N_PATCHES), -1))
    patch = jnp.where(top >= 0, ep["patch_log_mu"][jnp.maximum(top, 0)], 0.0)
    return jnp.minimum(ep["mu"] * jnp.exp(drift_log(ep, s) + patch), MU_MAX)


def _battery(ep, s):
    """Battery level now (start level minus drain), before the sag under load."""
    return s["bat0"] - ep["battery_drain"] * s["t_bat"]


def _steering(ep, s, steer_cmd, mu):
    """Commanded angle -> steering rate of the wheels, plus the new backlash and servo states."""
    delta = s["car"][9]
    target = steer_cmd * ep["steering_multiplier"]
    target = target * jnp.where(target >= 0.0, ep["steer_gain_left"], ep["steer_gain_right"])
    target = target * (1.0 + ep["steer_cubic"] * (target / ep["s_max"]) ** 2)
    # cornering load: the aligning torque of the front tyres pushes the wheels back and slows the servo
    load = jnp.clip(jnp.abs(s["car"][1] * s["car"][0]) / (mu * ep["g"]), 0.0, 1.0)
    target = target * (1.0 - ep["servo_load_angle"] * load)
    target = target + ep["steer_offset"] + s["trim"]
    # servo strength: cornering load and battery voltage (servo on the battery, not on a regulated rail)
    strength = (1.0 - ep["servo_load_rate"] * load) * (1.0 - ep["servo_battery"] * (1.0 - _battery(ep, s)))
    sv_max, sv_min = ep["sv_max"] * strength, ep["sv_min"] * strength
    half = 0.5 * ep["steer_backlash"]
    backlash = jnp.clip(s["backlash"], target - half, target + half)
    err = backlash - delta
    # first-order P servo (the gym's), with dead band
    rate_p = jnp.where(jnp.abs(err) > ep["steering_diff_low"], err * ep["servo_p"] * strength, 0.0)
    rate_p = jnp.clip(rate_p, sv_min, sv_max)
    # second-order servo: semi-implicit Euler of  d2 = w^2 err - 2 zeta w d1
    w, zeta = ep["servo_omega"] * jnp.sqrt(strength), ep["servo_zeta"]
    acc = jnp.where(jnp.abs(err) > ep["steering_diff_low"], w * w * err, 0.0) - 2.0 * zeta * w * s["servo_rate"]
    rate_2 = jnp.clip(s["servo_rate"] + DT * acc, sv_min, sv_max)
    rate = jnp.where(ep["servo_second_order"] > 0.5, rate_2, rate_p)
    rate = _steering_constraints(delta, rate, ep["s_min"], ep["s_max"], sv_min, sv_max)
    return rate, backlash, jnp.where(ep["servo_second_order"] > 0.5, rate, 0.0)


def _drive(ep, s, accel_cmd, mu):
    """Commanded acceleration -> longitudinal acceleration of the car, plus the new lag state."""
    v_x = s["car"][1]
    a = jnp.sign(accel_cmd) * jnp.maximum(jnp.abs(accel_cmd) - ep["accel_deadzone"], 0.0)
    a = _apply_longitudinal_multipliers(a, ep["brake_multiplier"], ep["accel_multiplier"])
    a = jnp.where((a < 0.0) & (v_x <= ep["v_dead"]), a * ep["reverse_gain"], a)  # reverse gear, not braking
    battery = _battery(ep, s) * (1.0 - ep["battery_sag"] * jnp.clip(jnp.abs(a) / ep["a_max"], 0.0, 1.0))
    a = jnp.where(a > 0.0, a * battery, a * (0.5 + 0.5 * battery))  # regenerative braking needs less voltage
    a = a * (1.0 - ep["heat_gain"] * s["heat"])  # hot motor: less torque per current
    alpha = jnp.where(ep["motor_tau"] > 1e-6, 1.0 - jnp.exp(-DT / jnp.maximum(ep["motor_tau"], 1e-6)), 1.0)
    a_act = s["a_act"] + alpha * (a - s["a_act"])
    # back-EMF: the drive force falls to zero at the no-load speed, which drops with the battery voltage
    v_nl = ep["motor_v_noload"] * battery
    a_lim = jnp.maximum(1.0 - jnp.maximum(v_x, 0.0) / v_nl, 0.0) * ep["a_max"] * ep["accel_multiplier"] * battery
    a_out = jnp.where(a_act > 0.0, jnp.minimum(a_act, a_lim), a_act)
    a_out = _accl_constraints(v_x, a_out, ep["a_min"], ep["a_max"], ep["v_min"], ep["v_max"], ep["v_switch"], mu,
                              ep["g"])
    a_out = a_out + jax.lax.stop_gradient(_rolling_resistance_accel(v_x, ep["c_rr"], ep["g"], ep["v_dead"]))
    return jnp.clip(a_out, -mu * ep["g"], mu * ep["g"]), a_act


def _physics(ep, car, delta_dot, v_x_dot, mu):
    """One ODE:ks_pacejka step with friction mu and per-axle grip ep['D_f'], ep['D_r']."""
    psi_dot, v_x, v_y, psi, _, _, s_x, s_y, _, delta = car
    lf, lr = ep["lf"], ep["lr"]
    p = _pacejka_step(s_x, s_y, delta, v_x, v_y, psi, psi_dot, delta_dot, v_x_dot, lf, lr, ep["h"], ep["m"],
                      ep["I_z"], ep["g"], ep["B_f"], ep["C_f"], ep["D_f"], ep["E_f"], ep["B_r"], ep["C_r"], ep["D_r"],
                      ep["E_r"], mu, ep["s_min"], ep["s_max"], DT, ep["curve_resistance_factor"], ep["v_dead"])
    s_pac = _next_step_output(p[6], p[3], p[4], p[5], p[0], p[1], p[2])
    k = _ks_step(s_x, s_y, delta, v_x, v_y, psi, delta_dot, v_x_dot, lr, lf + lr, ep["s_min"], ep["s_max"], DT)
    s_ks = _next_step_output(k[6], k[3], k[4], k[5], k[0], k[1], k[2])
    speed = jnp.sqrt(v_x * v_x + v_y * v_y)
    slide_f = (v_y + lf * psi_dot) * jnp.cos(delta) - v_x * jnp.sin(delta)
    slide_r = v_y - lr * psi_dot
    slide = jnp.maximum(jnp.abs(slide_f), jnp.abs(slide_r))
    w_speed = 1.0 / (1.0 + jnp.exp(-4.8 * (speed - ep["blend_speed"])))
    w_slide = 1.0 / (1.0 + jnp.exp(-10.0 * (slide - 0.5)))
    return _blend_states_circular_yaw(s_ks, s_pac, 1.0 - (1.0 - w_speed) * (1.0 - w_slide))


def residual(ep, car, applied):
    """Unmodelled accelerations [a_x, a_y, yaw acc]: a small tanh network of state and action, fixed per episode.

    Each output is bounded by its scale ``ep['res_scale']`` (tanh output layer)."""
    x = jnp.stack([car[1], car[2], car[0], car[9], applied[0], applied[1]]) / jnp.asarray(RES_SCALE_IN)
    h = jnp.tanh(ep["res_w1"] @ x + ep["res_b1"])
    return ep["res_scale"] * jnp.tanh(ep["res_w2"] @ h + ep["res_b2"])


def _ou(x, tau, sigma, noise):
    """Exact Ornstein-Uhlenbeck update over DT: stationary std ``sigma``, correlation time ``tau``."""
    a = jnp.exp(-DT / tau)
    return a * x + sigma * jnp.sqrt(1.0 - a * a) * noise


def step(ep, s, command, key):
    """Advance one episode by DT. ``command`` = [desired steering angle, acceleration] as sent this step."""
    k = jax.random.split(key, 5)
    # gym_bridge low-passes both commands before sending them (alpha per 40 ms control step; 1 = off)
    a10 = 1.0 - (1.0 - ep["cmd_lowpass"]) ** 0.25
    cmd_f = s["cmd_f"] + a10 * (command - s["cmd_f"])
    buf = jnp.roll(s["buf"], 1, axis=0).at[0].set(cmd_f)
    # delay in steps: episode delay + slow drift, plus jitter (a late packet), separately for steering and throttle
    jitter = (jax.random.uniform(k[4], (2,)) < ep["delay_jitter"]).astype(jnp.int32)
    delay_s = jnp.stack([ep["delay_steer"], ep["delay_accel"]]) + s["delay_ou"]
    idx = jnp.clip(jnp.round(delay_s / DT).astype(jnp.int32) + jitter, 0, DELAY_SLOTS - 1)
    delayed = jnp.stack([buf[idx[0], 0], buf[idx[1], 1]])
    dropped = jax.random.uniform(k[0]) < ep["drop_prob"]
    applied = jnp.where(dropped, s["applied"], delayed)

    # command resolution, then short-correlated noise at the actuators
    q = jnp.stack([ep["quant_steer"], ep["quant_accel"]])
    actuated = jnp.where(q > 0.0, jnp.round(applied / jnp.maximum(q, 1e-9)) * q, applied) + s["cmd_noise"]

    mu = _friction(ep, s)
    delta_dot, backlash, servo_rate = _steering(ep, s, actuated[0], mu)
    v_x_dot, a_act = _drive(ep, s, actuated[1], mu)
    car = _physics(ep, s["car"], delta_dot, v_x_dot, mu)

    # residual accelerations, faded out at standstill (static friction holds a parked car)
    v_x, v_y, psi = car[1], car[2], car[3]
    moving = jnp.sqrt(v_x * v_x + v_y * v_y)
    moving = moving / (moving + 1.0)
    sx, sy = ep["slope_x"], ep["slope_y"]  # world-frame gravity component [m/s^2]
    slope_bx = jnp.cos(psi) * sx + jnp.sin(psi) * sy
    slope_by = -jnp.sin(psi) * sx + jnp.cos(psi) * sy
    bump = (jax.random.uniform(k[1]) < ep["bump_rate"] * DT) * jax.random.normal(k[2], (2,)) * ep["bump_size"]
    res = residual(ep, car, applied)
    car = car.at[1].add(moving * DT * (res[0] + slope_bx))
    car = car.at[2].add(moving * (DT * (res[1] + slope_by) + bump[0]))
    car = car.at[0].add(moving * (DT * res[2] + bump[1] * ep["bump_yaw_ratio"]))

    n = jax.random.normal(k[3], (5,))
    heat_in = (a_act / ep["a_max"]) ** 2  # copper losses ~ current^2
    out = {
        "car": car, "buf": buf, "applied": applied, "cmd_f": cmd_f, "backlash": backlash, "servo_rate": servo_rate, "a_act": a_act,
        "mu_ou": _ou(s["mu_ou"], ep["mu_tau"], ep["mu_sigma"], n[0]),
        "trim": _ou(s["trim"], ep["trim_tau"], ep["trim_sigma"], n[1]),
        "delay_ou": _ou(s["delay_ou"], ep["delay_drift_tau"], ep["delay_drift"], n[2]),
        # exact discretisation of the 2-D OU: decay per channel, driving noise with Cholesky factor cmd_noise_chol
        "cmd_noise": ep["cmd_noise_decay"] * s["cmd_noise"] + ep["cmd_noise_chol"] @ n[3:5],
        "heat": s["heat"] + (1.0 - jnp.exp(-DT / ep["heat_tau"])) * (heat_in - s["heat"]),
        "t": s["t"] + DT, "bat0": s["bat0"], "t_bat": s["t_bat"] + DT, "t_mu": s["t_mu"] + DT, "t_warm": s["t_warm"] + DT,
    }
    info = {"mu": mu, "applied": actuated}
    return out, info


@partial(jax.jit, static_argnames=("record",))
def rollout(ep, s0, commands, key, record=True):
    """Run one episode over ``commands`` (T, 2), one per DT. Returns final state and per-step car states and mu."""
    keys = jax.random.split(key, commands.shape[0])

    def body(s, xs):
        c, kk = xs
        s, info = step(ep, s, c, kk)
        return s, ((s["car"], info["mu"]) if record else None)

    return jax.lax.scan(body, s0, (commands, keys))


@jax.jit
def rollout_batch(eps, s0s, commands, keys):
    """``rollout`` over a batch: every argument has a leading episode axis."""
    return jax.vmap(lambda e, s, c, k: rollout(e, s, c, k, True))(eps, s0s, commands, keys)
