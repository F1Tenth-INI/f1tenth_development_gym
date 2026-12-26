"""Checks of the dynamics.

    python -m RandomizedSimulator.vehicle_model.check   (from the gym root)

1. With every disturbance off, the model equals the gym's car_dynamics_pacejka_jax (ODE:ks_pacejka).
2. Speed of a batched rollout.
3. Spread: the same command sequence on 12 sampled episodes, plotted to OUT.
4. Strength of each disturbance group: open-loop error after 0.5 s of the told car (no disturbances) against the
   disturbed car, from the disturbed car's states while driving, like the real-car validation of the gym model.
"""
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from RandomizedSimulator.vehicle_model import disturbances as D
from RandomizedSimulator.vehicle_model import model as M
from sim.f110_sim.envs.dynamic_model_pacejka_jax import car_dynamics_pacejka_jax
from utilities.car_files.vehicle_parameters import VehicleParameters

CAR = "yokomo1_car_parameters.yml"
OUT = sys.argv[1] if len(sys.argv) > 1 else "dynamics_check.png"


def commands(rng, T):
    """Smooth random driving commands at the 0.04 s control rate, held for 4 sim steps."""
    n = T // 4 + 1
    steer = np.cumsum(rng.normal(0, 0.08, n)); steer = np.clip(steer - np.convolve(steer, np.ones(25) / 25, "same"), -0.5, 0.5)
    acc = np.clip(2.0 + np.cumsum(rng.normal(0, 0.6, n)) * 0.3, -5, 5)
    return np.repeat(np.stack([steer, acc], 1), 4, 0)[:T].astype(np.float32)


def off_spec():
    spec = D.load_spec()
    spec["mu_expected"] = [0.9, 0.9]
    for g in spec["groups"].values():
        g["p"] = 0.0
    return spec


def check_equal():
    nominal = D.load_car(CAR, delay=0.0)
    ep, _ = D.sample(nominal, off_spec(), np.random.default_rng(0))
    ep = {k: jnp.asarray(v) for k, v in ep.items()}
    params = jnp.asarray(VehicleParameters(CAR).to_np_array())
    rng = np.random.default_rng(1)
    worst = 0.0
    for trial in range(3):
        x0 = np.zeros(10, np.float32); x0[3] = rng.uniform(-3, 3); x0[4], x0[5] = np.cos(x0[3]), np.sin(x0[3])
        x0[1] = rng.uniform(0, 3)
        cmd = commands(rng, 1500)
        key = jax.random.PRNGKey(0)
        s0 = M.init_state(x0, ep)
        _, (cars, _) = M.rollout(ep, s0, jnp.asarray(cmd), key)
        ref = []
        xr = jnp.asarray(x0)
        step_ref = jax.jit(lambda x, u: car_dynamics_pacejka_jax(x, u, params, 0.01, 1, "ODE:ks_pacejka"))
        for t in range(1500):
            xr = step_ref(xr, jnp.asarray(cmd[t])); ref.append(np.asarray(xr))
        ref = np.array(ref); cars = np.asarray(cars)
        err = np.abs(ref - cars).max(axis=0)
        worst = max(worst, float(err.max()))
        print(f"  trial {trial}: max |difference| over 15 s per state entry: {np.array2string(err, precision=2)}"
              f"  (final speed {ref[-1, 1]:.2f} m/s, final pos {ref[-1, 6]:.1f},{ref[-1, 7]:.1f})")
    print(f"1. equal to the gym model with everything off: max difference {worst:.2e}")


def bench(n=1024, T=2500):
    nominal, spec = D.load_car(CAR), D.load_spec()
    rng = np.random.default_rng(2)
    t0 = time.time(); eps, _ = D.sample_batch(nominal, spec, rng, n); t_sample = time.time() - t0
    x0 = np.zeros((n, 10), np.float32); x0[:, 4] = 1.0
    s0 = jax.vmap(M.init_state)(jnp.asarray(x0), eps)
    cmd = jnp.asarray(np.stack([commands(rng, T) for _ in range(n)]))
    keys = jax.random.split(jax.random.PRNGKey(3), n)
    out = M.rollout_batch(eps, s0, cmd, keys); jax.block_until_ready(out)
    t0 = time.time(); out = M.rollout_batch(eps, s0, cmd, keys); jax.block_until_ready(out); dt = time.time() - t0
    finite = np.isfinite(np.asarray(out[1][0])).all(axis=(1, 2)).mean()
    print(f"2. {n} episodes x {T} steps ({T * 0.01:.0f} s): {dt:.2f} s on {jax.devices()[0].platform}, "
          f"{n * T / dt / 1e6:.1f} M steps/s; sampling {n} episodes {t_sample * 1000:.0f} ms; finite {finite * 100:.0f} %")


def spread(n=12, T=3000):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    nominal, spec = D.load_car(CAR), D.load_spec()
    rng = np.random.default_rng(4)
    cmd = commands(np.random.default_rng(5), T)
    eps, tolds = D.sample_batch(nominal, spec, rng, n)
    off, _ = D.sample_batch(nominal, off_spec(), rng, 1)
    eps = {k: np.concatenate([off[k], v]) for k, v in eps.items()}
    x0 = np.zeros((n + 1, 10), np.float32); x0[:, 4] = 1.0
    s0 = jax.vmap(M.init_state)(jnp.asarray(x0), eps)
    _, (cars, mus) = M.rollout_batch(eps, s0, jnp.asarray(np.repeat(cmd[None], n + 1, 0)),
                                     jax.random.split(jax.random.PRNGKey(6), n + 1))
    cars, mus = np.asarray(cars), np.asarray(mus)
    t = np.arange(T) * 0.01
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for i in range(n + 1):
        kw = dict(color="k", lw=2, label="no disturbances, mu 0.9") if i == 0 else dict(lw=0.8, alpha=0.8)
        ax[0, 0].plot(cars[i, :, 6], cars[i, :, 7], **kw)
        ax[0, 1].plot(t, cars[i, :, 1], **kw)
        ax[1, 0].plot(t, cars[i, :, 0], **kw)
        ax[1, 1].plot(t, mus[i], **kw)
    ax[0, 0].set(title="same commands: path [m]", aspect="equal"); ax[0, 0].legend(fontsize=8)
    ax[0, 1].set(title="v_x [m/s]", xlabel="t [s]"); ax[1, 0].set(title="yaw rate [rad/s]", xlabel="t [s]")
    ax[1, 1].set(title="friction mu(t, x, y)", xlabel="t [s]")
    fig.tight_layout(); fig.savefig(OUT, dpi=110)
    print(f"3. spread plot -> {OUT}")


def drive(eps, T, seed):
    """Closed-loop driving: smooth random steering, P speed control to a random target speed (changes every 3 s).
    Returns car states (n, T, 10), commands (n, T, 2), mu (n, T) and the episode states at every step."""
    n = len(eps["mu"])
    rng = np.random.default_rng(seed)
    steer = np.zeros((n, T), np.float32)
    for t in range(1, T):  # OU, tau 0.7 s, std 0.2 rad
        steer[:, t] = steer[:, t - 1] * np.exp(-0.01 / 0.7) + 0.2 * np.sqrt(1 - np.exp(-0.02 / 0.7)) * rng.normal(size=n)
    steer = np.repeat(steer[:, ::4], 4, 1)[:, :T]  # held for the 0.04 s control step
    v_tgt = np.repeat(rng.uniform(1.5, 7.0, (n, T // 300 + 1)), 300, 1)[:, :T].astype(np.float32)
    x0 = np.zeros((n, 10), np.float32); x0[:, 4] = 1.0; x0[:, 1] = 1.0
    s0 = jax.vmap(M.init_state)(jnp.asarray(x0), eps)

    @jax.jit
    def run(eps, s0, steer, v_tgt, keys):
        def one(ep, s, st, vt, key):
            def body(s, xs):
                sc, v, kk = xs
                a = jnp.clip(2.0 * (v - s["car"][1]), -5.0, 5.0)
                c = jnp.stack([sc, a])
                s2, info = M.step(ep, s, c, kk)
                return s2, (s2["car"], c, info["mu"], s)
            return jax.lax.scan(body, s, (st, vt, jax.random.split(key, st.shape[0])))[1]
        return jax.vmap(one)(eps, s0, steer, v_tgt, keys)

    return run(eps, s0, jnp.asarray(steer), jnp.asarray(v_tgt), jax.random.split(jax.random.PRNGKey(seed), n))


def window_errors(eps, nom_eps, T=3000, H=50, n_win=20, seed=0):
    """Open-loop error of the nominal model after H steps, started from the disturbed car's states."""
    cars, cmds, _, states = drive(eps, T, seed)
    n = cars.shape[0]
    t0 = np.linspace(500, T - H - 1, n_win).astype(int)
    # nominal start state: the true car state and command history, actuator states as the nominal model has them
    idx = np.arange(n)
    def take(x, t): return jnp.asarray(np.asarray(x)[idx[:, None], t[None, :]])
    s_car = take(states["car"], t0)
    s_buf = take(states["buf"], t0)
    nomw = {k: np.repeat(v, n_win, 0) for k, v in nom_eps.items()}
    flat = lambda x: x.reshape((n * n_win,) + x.shape[2:])
    s0 = jax.vmap(M.init_state)(flat(s_car), nomw)
    s0["buf"] = flat(s_buf)
    s0["applied"] = s0["buf"][jnp.arange(n * n_win), jnp.clip(jnp.round(nomw["delay_steer"] / M.DT).astype(int), 0, M.DELAY_SLOTS - 1)]
    c = np.asarray(cmds)
    win_cmd = jnp.asarray(np.stack([c[:, t:t + H] for t in t0], 1)).reshape(n * n_win, H, 2)
    _, (pred, _) = M.rollout_batch(nomw, s0, win_cmd, jax.random.split(jax.random.PRNGKey(1), n * n_win))
    true = flat(take(cars, t0 + H - 1))
    p = np.asarray(pred)[:, -1]; tr = np.asarray(true)
    dpsi = np.angle(np.exp(1j * (p[:, 3] - tr[:, 3])))
    return {"yaw rate": np.abs(p[:, 0] - tr[:, 0]), "v_x": np.abs(p[:, 1] - tr[:, 1]),
            "heading": np.degrees(np.abs(dpsi)), "position": np.hypot(p[:, 6] - tr[:, 6], p[:, 7] - tr[:, 7]),
            "finite": np.isfinite(np.asarray(cars)).all(axis=(1, 2))}


def strength(n=256):
    nominal, spec = D.load_car(CAR), D.load_spec()
    groups = [g for g in spec["groups"] if g != "car_base"]
    rows = [("only car_base", [])] + [(g, [g]) for g in groups] + [("all (default spec)", None)]
    print("4. open-loop error after 0.5 s, told car vs disturbed car (median / 90th percentile / RMS)")
    print(f"   {'groups on':22s} {'yaw rate rad/s':>22s} {'v_x m/s':>20s} {'heading deg':>20s} {'position m':>20s}")
    for name, on in rows:
        sp = D.load_spec()
        for g, v in sp["groups"].items():
            if on is not None and g != "car_base":
                v["p"] = 1.0 if g in on else 0.0
        rng = np.random.default_rng(10)
        eps, tolds = D.sample_batch(nominal, sp, rng, n)
        nom = D.stack([D.nominal_ep(t) for t in tolds])
        e = window_errors(eps, nom)
        cols = []
        for k in ("yaw rate", "v_x", "heading", "position"):
            x = e[k][np.isfinite(e[k])]
            cols.append(f"{np.median(x):6.2f} {np.percentile(x, 90):6.2f} {np.sqrt(np.mean(x ** 2)):6.2f}")
        print(f"   {name:22s} " + "  ".join(f"{c:>20s}" for c in cols) + f"   finite {e['finite'].mean() * 100:.0f} %")
    print("   real car vs fitted gym model (RMSE, README_dynamics_model 4.5): yaw rate 0.26, v_x 0.27, heading 6.3, "
          "position 0.15;  with the unfitted car file: 0.59, 0.53, 14.9, 0.24")


if __name__ == "__main__":
    which = sys.argv[2] if len(sys.argv) > 2 else "all"
    if which in ("all", "equal"): check_equal()
    if which in ("all", "bench"): bench()
    if which in ("all", "spread"): spread()
    if which in ("all", "strength"): strength()
